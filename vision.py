import glob
import math
import os
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLO

cv2.setNumThreads(1)

VIEW_W = 800
VIEW_H = 500
RAY_ANGLES = [-150, -120, -90, -60, -30]  # far-left to far-right
MAX_RAY_DIST = 240
VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


def _find_yolo_weights():
    for pattern in ("yolo*.pt", "*.pt"):
        for path in sorted(glob.glob(pattern)):
            if "yolo" in os.path.basename(path).lower():
                return path
    return "yolov8n.pt"


def find_game_rect(page):
    try:
        rect = page.evaluate("""() => {
            const els = [...document.querySelectorAll('iframe, canvas')];
            let best = null;
            let bestArea = 0;
            for (const el of els) {
                const r = el.getBoundingClientRect();
                const x = Math.max(0, Math.round(r.left));
                const y = Math.max(0, Math.round(r.top));
                const x2 = Math.min(window.innerWidth, Math.round(r.right));
                const y2 = Math.min(window.innerHeight, Math.round(r.bottom));
                const w = x2 - x;
                const h = y2 - y;
                if (w >= 320 && h >= 220 && w * h > bestArea) {
                    bestArea = w * h;
                    best = {x, y, w, h};
                }
            }
            return best;
        }""")
        if rect:
            return rect
    except Exception:
        pass
    return {"x": 0, "y": 0, "w": VIEW_W, "h": VIEW_H}


def crop_to_game(frame, rect):
    if frame is None or rect is None:
        return frame
    fh, fw = frame.shape[:2]
    if isinstance(rect, dict):
        rx = rect.get("x", 0)
        ry = rect.get("y", 0)
        rw = rect.get("w", VIEW_W)
        rh = rect.get("h", VIEW_H)
    else:
        rx, ry, rw, rh = rect

    sx, sy = fw / float(VIEW_W), fh / float(VIEW_H)
    x1 = int(np.clip(rx * sx, 0, fw - 10))
    y1 = int(np.clip(ry * sy, 0, fh - 10))
    x2 = int(np.clip((rx + rw) * sx, x1 + 10, fw))
    y2 = int(np.clip((ry + rh) * sy, y1 + 10, fh))
    return cv2.resize(frame[y1:y2, x1:x2], (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)


class TrackVision:
    def __init__(self):
        self.prev_gray = None
        self.frame_idx = 0
        self.asphalt_v = 95.0

        self.cached_rival = (0.0, 0.0, 0.0, None)
        self.all_rivals = []
        self.rival_info = self._empty_rival_info()
        self._last_rival_t = 0.0
        self._prev_rival_dx = 0.0
        self._prev_rival_close = 0.0
        self._smooth_closing = 0.0
        self._smooth_lat = 0.0

        # Dashed centerline polynomial: x_norm(d) = curv*d^2 + heading*d + offset
        self.pred_curv = 0.0
        self.pred_heading = 0.0
        self.pred_offset = 0.0
        self.pred_steer = 0.0
        self.pred_wall_risk = 0.0
        self.prev_pred_steer = 0.0

        self.dash_locked = False
        self.dash_count = 0
        self.dash_miss_frames = 99
        self._has_dash_history = False

        # Negative means the car is left of the centerline, positive means right
        self.lane_pos = 0.0
        self.lane_vel = 0.0
        self.road_locked = False
        self.wall_proximity = (0.0, 0.0, 0.0)

        self.close_kernel = np.ones((5, 5), np.uint8)
        self.edge_kernel = np.ones((3, 3), np.uint8)
        self.dash_cleanup_kernel = np.ones((3, 3), np.uint8)
        self.tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))

        self._yolo_lock = threading.Lock()
        self._yolo_event = threading.Event()
        self._pending_frame = None
        self._worker = None
        self._stop = False

        try:
            weights = _find_yolo_weights()
            self.yolo = YOLO(weights)
            self._worker = threading.Thread(target=self._yolo_worker, daemon=True)
            self._worker.start()
            print(f"vision: loaded {weights}")
        except Exception as exc:
            print(f"vision: YOLO unavailable ({exc}), falling back to OpenCV only")
            self.yolo = None

    @staticmethod
    def _empty_rival_info():
        return {
            "seen": False,
            "dx": 0.0,
            "close": 0.0,
            "closing_speed": 0.0,
            "lat_vel": 0.0,
            "width": 0.0,
            "state": "CLEAR",
            "bbox": None,
        }

    def close(self):
        self._stop = True
        self._yolo_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)

    def _yolo_worker(self):
        while not self._stop:
            self._yolo_event.wait(timeout=0.5)
            self._yolo_event.clear()
            if self._stop:
                break

            with self._yolo_lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue

            rivals = self._run_yolo(frame)
            self._update_rival_state(rivals)

    def _run_yolo(self, frame):
        rivals = []
        try:
            results = self.yolo.predict(frame, imgsz=256, conf=0.22, verbose=False)
            for box in results[0].boxes:
                if int(box.cls[0].item()) not in VEHICLE_CLASSES:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cx = (x1 + x2) / 2.0
                bw = float(x2 - x1) / VIEW_W

                # Ignore far horizon detections and the player's own car near bottom-center
                if y2 < VIEW_H * 0.35 or bw > 0.45:
                    continue
                if y2 > VIEW_H * 0.72 and abs(cx - VIEW_W / 2.0) < VIEW_W * 0.18:
                    continue

                close = float(np.clip((y2 - VIEW_H * 0.34) / (VIEW_H * 0.42), 0.0, 1.0))
                dx = float(np.clip((cx - VIEW_W / 2.0) / (VIEW_W / 2.0), -1.0, 1.0))
                rivals.append((dx, close, bw, (x1, y1, x2, y2)))
        except Exception:
            pass
        return rivals

    def _update_rival_state(self, rivals):
        now = time.perf_counter()
        self.all_rivals = rivals

        if not rivals:
            self._smooth_closing *= 0.5
            self._smooth_lat *= 0.5
            self.cached_rival = (0.0, 0.0, 0.0, None)
            self.rival_info = self._empty_rival_info()
            return

        dx, close, bw, bbox = max(rivals, key=lambda r: r[1] - 0.35 * abs(r[0]))
        dt = now - self._last_rival_t

        if 0.04 < dt < 0.65 and abs(dx - self._prev_rival_dx) < 0.32:
            raw_closing = float(np.clip((close - self._prev_rival_close) / dt, -2.0, 2.0))
            raw_lat = float(np.clip((dx - self._prev_rival_dx) / dt, -2.0, 2.0))
            self._smooth_closing = 0.55 * self._smooth_closing + 0.45 * raw_closing
            self._smooth_lat = 0.55 * self._smooth_lat + 0.45 * raw_lat
        else:
            self._smooth_closing = 0.0
            self._smooth_lat = 0.0

        self._prev_rival_dx = dx
        self._prev_rival_close = close
        self._last_rival_t = now

        if self._smooth_closing > 0.14:
            state = "CLOSING"
        elif self._smooth_closing < -0.14 and abs(dx) > 0.20:
            state = "PASSING_US"
        elif close > 0.32:
            state = "DRAFTING"
        else:
            state = "AHEAD"

        self.cached_rival = (dx, close, 1.0, bbox)
        self.rival_info = {
            "seen": True,
            "dx": dx,
            "close": close,
            "closing_speed": self._smooth_closing,
            "lat_vel": self._smooth_lat,
            "width": bw,
            "state": state,
            "bbox": bbox,
        }

    def _asphalt_masks(self, frame, v_bias=0):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        patch = hsv[
            int(VIEW_H * 0.57):int(VIEW_H * 0.63),
            int(VIEW_W * 0.44):int(VIEW_W * 0.56),
        ]
        med_s = float(np.median(patch[:, :, 1]))
        med_v = float(np.median(patch[:, :, 2]))
        if med_s < 55.0 and 30.0 < med_v < 150.0:
            self.asphalt_v = 0.90 * self.asphalt_v + 0.10 * med_v

        v_low = max(18, int(self.asphalt_v - 44 - v_bias))
        v_high = min(165, int(self.asphalt_v + 34 + v_bias))
        s_high = int(np.clip(58 + v_bias // 2, 40, 80))
        raw_mask = cv2.inRange(hsv, (0, 0, v_low), (180, s_high, v_high))
        raw_mask[:int(VIEW_H * 0.34), :] = 0
        raw_mask[int(VIEW_H * 0.67):, :] = 0

        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 135)
        edges = cv2.dilate(edges, self.edge_kernel, iterations=1)
        cut_mask = cv2.bitwise_and(raw_mask, cv2.bitwise_not(edges))

        num_labels, labels, _, _ = cv2.connectedComponentsWithStats(cut_mask, connectivity=8)
        seed = labels[int(VIEW_H * 0.55):int(VIEW_H * 0.65), int(VIEW_W * 0.36):int(VIEW_W * 0.64)]

        best_lbl = 0
        best_cnt = 140
        for lbl in range(1, num_labels):
            cnt = int(np.sum(seed == lbl))
            if cnt > best_cnt:
                best_cnt = cnt
                best_lbl = lbl

        if best_lbl > 0:
            self.road_locked = True
            road_mask = (labels == best_lbl).astype(np.uint8) * 255
        else:
            self.road_locked = False
            road_mask = raw_mask
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, self.close_kernel)
        return road_mask, raw_mask, hsv, gray

    def _detect_center_dashes(self, hsv, gray, raw_road_mask, v_bias):
        y_top = int(VIEW_H * 0.36)
        y_bot = int(VIEW_H * 0.66)

        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, self.tophat_kernel)
        th_thresh = int(np.clip(20 - v_bias // 2, 10, 34))
        bright_v = int(np.clip(self.asphalt_v + 28 - v_bias // 2, 118, 195))

        white_cand = cv2.inRange(hsv, (0, 0, bright_v), (180, 90, 255))
        yellow_cand = cv2.inRange(hsv, (14, 65, max(125, bright_v)), (40, 255, 255))
        color_cand = cv2.bitwise_or(white_cand, yellow_cand)

        dash_mask = cv2.bitwise_and(color_cand, (tophat > th_thresh).astype(np.uint8) * 255)
        dash_mask[:y_top, :] = 0
        dash_mask[y_bot:, :] = 0

        # Mask out rival boxes so roof stripes don't get picked up as dashes
        for _, _, _, (rx1, ry1, rx2, ry2) in self.all_rivals:
            pad = 6
            dash_mask[
                max(0, ry1 - pad):min(VIEW_H, ry2 + pad),
                max(0, rx1 - pad):min(VIEW_W, rx2 + pad),
            ] = 0

        dash_mask = cv2.morphologyEx(dash_mask, cv2.MORPH_CLOSE, self.dash_cleanup_kernel)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(dash_mask, connectivity=8)

        candidates = []
        y_span = float(max(1, y_bot - y_top))
        for lbl in range(1, num_labels):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

            depth = float(np.clip((cy - y_top) / y_span, 0.0, 1.0))
            max_w = int(12 + 24 * depth)
            max_h = int(28 + 52 * depth)
            if area < 7 or w < 2 or w > max_w or h < 3 or h > max_h:
                continue
            if w > h * 2.4 and w > 14:
                continue

            # Center dashes must have asphalt on both sides; edge lines only have it on one
            flank_pad = int(4 + 5 * depth)
            flank_w = int(12 + 12 * depth)
            lx1, lx2 = max(0, x - flank_pad - flank_w), max(0, x - flank_pad)
            rx1, rx2 = min(VIEW_W, x + w + flank_pad), min(VIEW_W, x + w + flank_pad + flank_w)
            if (lx2 - lx1) < 5 or (rx2 - rx1) < 5:
                continue

            left_asphalt = float(np.mean(raw_road_mask[y:y + h, lx1:lx2] > 0))
            right_asphalt = float(np.mean(raw_road_mask[y:y + h, rx1:rx2] > 0))
            if left_asphalt < 0.42 or right_asphalt < 0.42:
                continue

            score = min(left_asphalt, right_asphalt) * math.sqrt(float(area))
            candidates.append((cx, cy, score, (x, y, w, h)))

        return candidates

    def _cast_rays(self, mask, hud):
        ox = VIEW_W // 2
        oy = int(VIEW_H * 0.62)
        min_y = int(VIEW_H * 0.34)
        rays = []

        for deg in RAY_ANGLES:
            rad = math.radians(deg)
            dx, dy = math.cos(rad), math.sin(rad)
            hit_dist = 0
            misses = 0
            end_x, end_y = ox, oy

            for d in range(8, MAX_RAY_DIST + 1, 3):
                x = int(ox + d * dx)
                y = int(oy + d * dy)
                if x < 0 or x >= VIEW_W or y < min_y or y >= VIEW_H:
                    break
                if mask[y, x] > 0:
                    hit_dist = d
                    end_x, end_y = x, y
                    misses = 0
                else:
                    misses += 1
                    if misses >= 3:
                        break

            val = float(hit_dist) / MAX_RAY_DIST
            rays.append(val)
            color = (60, 230, 90) if val > 0.50 else ((0, 180, 255) if val > 0.25 else (50, 60, 255))
            cv2.line(hud, (ox, oy), (end_x, end_y), color, 1, cv2.LINE_AA)

        cv2.circle(hud, (ox, oy), 4, (255, 255, 0), -1)
        return rays

    def _estimate_motion(self, frame):
        roi = frame[int(VIEW_H * 0.36):int(VIEW_H * 0.64), int(VIEW_W * 0.15):int(VIEW_W * 0.85)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return 0.35

        diff = float(np.mean(cv2.absdiff(gray, self.prev_gray)))
        self.prev_gray = gray
        return float(np.clip(diff / 22.0, 0.0, 1.0))

    def _sample_road_edges(self, road_mask, y_base, y_span):
        edge_ds, lxs, rxs = [], [], []
        for frac in (0.62, 0.56, 0.50, 0.44, 0.39):
            yc = int(VIEW_H * frac)
            band = road_mask[max(0, yc - 4):min(VIEW_H, yc + 5), :]
            cols = np.where(np.mean(band > 0, axis=0) > 0.30)[0]
            if len(cols) >= 24:
                lx = float(np.percentile(cols, 4))
                rx = float(np.percentile(cols, 96))
                if rx - lx >= 36.0:
                    edge_ds.append(float(np.clip((y_base - yc) / y_span, 0.0, 1.0)))
                    lxs.append(lx)
                    rxs.append(rx)

        near_half_w = float(np.clip(0.5 * (rxs[0] - lxs[0]), 95.0, 240.0)) if rxs else 155.0
        if len(edge_ds) >= 2:
            edge_d_arr = np.array(edge_ds, dtype=np.float64)
            l_norm = (np.array(lxs, dtype=np.float64) - VIEW_W * 0.5) / near_half_w
            r_norm = (np.array(rxs, dtype=np.float64) - VIEW_W * 0.5) / near_half_w
        else:
            edge_d_arr = np.array([0.0, 1.0], dtype=np.float64)
            l_norm = np.array([-0.85, -0.55], dtype=np.float64)
            r_norm = np.array([0.85, 0.55], dtype=np.float64)
        return near_half_w, edge_d_arr, l_norm, r_norm

    def _filter_dash_candidates(self, dash_cands, near_half_w, y_base, y_span):
        if not dash_cands:
            return []

        filtered = []
        for cx, cy, score, box in dash_cands:
            d = float(np.clip((y_base - cy) / y_span, 0.0, 1.0))
            if self._has_dash_history and self.dash_miss_frames <= 12:
                exp_x = VIEW_W * 0.5 + (
                    self.pred_curv * (d ** 2) + self.pred_heading * d + self.pred_offset
                ) * near_half_w
                dist_px = abs(cx - exp_x)
                if dist_px <= 135.0:
                    filtered.append((d, cx, cy, score / (1.0 + dist_px / 55.0), box))
            else:
                dist_mid = abs(cx - VIEW_W * 0.5)
                filtered.append((d, cx, cy, score / (1.0 + dist_mid / 120.0), box))

        if not filtered:
            for cx, cy, score, box in dash_cands:
                d = float(np.clip((y_base - cy) / y_span, 0.0, 1.0))
                filtered.append((d, cx, cy, score, box))
        return filtered

    @staticmethod
    def _ridge_fit(design, target, weights, reg):
        mat = (design.T * weights) @ design + np.diag(reg)
        rhs = (design.T * weights) @ target
        return [float(v) for v in np.linalg.solve(mat, rhs)]

    def _fit_centerline(self, filtered, rays, near_half_w):
        inliers = filtered
        a, b, c = self.pred_curv, self.pred_heading, self.pred_offset

        if len(filtered) >= 3:
            d_arr = np.array([p[0] for p in filtered], dtype=np.float64)
            x_arr = (np.array([p[1] for p in filtered], dtype=np.float64) - VIEW_W * 0.5) / near_half_w
            w_arr = np.array([p[3] for p in filtered], dtype=np.float64)

            phi = np.stack([d_arr ** 2, d_arr, np.ones_like(d_arr)], axis=1)
            a1, b1, c1 = self._ridge_fit(phi, x_arr, w_arr, [0.24, 0.08, 0.01])

            pred_px = VIEW_W * 0.5 + (a1 * (d_arr ** 2) + b1 * d_arr + c1) * near_half_w
            keep = [i for i, p in enumerate(filtered) if abs(p[1] - pred_px[i]) <= 44.0]
            if len(keep) >= 2:
                inliers = [filtered[i] for i in keep]
                d_in, x_in, w_in = d_arr[keep], x_arr[keep], w_arr[keep]
                if len(keep) >= 3:
                    phi2 = np.stack([d_in ** 2, d_in, np.ones_like(d_in)], axis=1)
                    a, b, c = self._ridge_fit(phi2, x_in, w_in, [0.22, 0.07, 0.01])
                else:
                    phi2 = np.stack([d_in, np.ones_like(d_in)], axis=1)
                    b, c = self._ridge_fit(phi2, x_in, w_in, [0.08, 0.01])
                    a = self.pred_curv * 0.70
            else:
                a, b, c = a1, b1, c1

            self.dash_locked = True
            self.dash_miss_frames = 0
            self._has_dash_history = True

        elif len(filtered) == 2:
            d_arr = np.array([p[0] for p in filtered], dtype=np.float64)
            x_arr = (np.array([p[1] for p in filtered], dtype=np.float64) - VIEW_W * 0.5) / near_half_w
            w_arr = np.array([p[3] for p in filtered], dtype=np.float64)
            if abs(d_arr[1] - d_arr[0]) > 0.06:
                phi = np.stack([d_arr, np.ones_like(d_arr)], axis=1)
                b, c = self._ridge_fit(phi, x_arr, w_arr, [0.08, 0.01])
                a = self.pred_curv * 0.75
            else:
                c = float(np.average(x_arr, weights=w_arr))
                b = self.pred_heading * 0.80
                a = self.pred_curv * 0.75
            self.dash_locked = True
            self.dash_miss_frames = 0
            self._has_dash_history = True

        elif len(filtered) == 1:
            d0, cx0, _, _, _ = filtered[0]
            x0 = (cx0 - VIEW_W * 0.5) / near_half_w
            a = self.pred_curv * 0.80
            b = self.pred_heading * 0.85
            c = float(x0 - (a * (d0 ** 2) + b * d0))
            self.dash_locked = True
            self.dash_miss_frames = 0
            self._has_dash_history = True

        else:
            # Bridge short gaps between dashes before falling back to ray symmetry
            self.dash_miss_frames += 1
            self.dash_locked = False
            if self.dash_miss_frames <= 10 and self._has_dash_history:
                a = self.pred_curv * 0.90
                b = self.pred_heading * 0.90
                c = self.pred_offset * 0.92
            else:
                ray_asym = (0.45 * rays[4] + 0.55 * rays[3]) - (0.45 * rays[0] + 0.55 * rays[1])
                a = float(np.clip(ray_asym * 0.8, -0.9, 0.9))
                b = float(np.clip(ray_asym * 0.6, -0.9, 0.9))
                c = float(np.clip(ray_asym * 0.5, -0.9, 0.9))

        self.dash_count = len(inliers) if self.dash_locked else 0
        return a, b, c, inliers

    def _pick_steer_arc(self, eval_ds, target_xs, left_bounds, right_bounds, near_half_w):
        candidates = (-0.85, -0.55, -0.26, 0.0, 0.26, 0.55, 0.85)
        step_weights = np.linspace(1.50, 0.70, len(eval_ds))
        safe_margin = 0.26

        best_u = 0.0
        best_cost = 1e9
        straight_wall_pen = 0.0

        for u in candidates:
            cost = 0.10 * ((u - self.prev_pred_steer) ** 2)
            wall_pen_sum = 0.0

            for idx, d in enumerate(eval_ds):
                x_car = u * (d ** 1.40) * 1.05
                cost += float(step_weights[idx]) * ((x_car - target_xs[idx]) ** 2) * 2.8

                xl, xr = left_bounds[idx], right_bounds[idx]
                if x_car < xl + safe_margin:
                    pen = ((xl + safe_margin) - x_car) ** 2 * 14.0
                    cost += pen
                    wall_pen_sum += pen
                elif x_car > xr - safe_margin:
                    pen = (x_car - (xr - safe_margin)) ** 2 * 14.0
                    cost += pen
                    wall_pen_sum += pen

                for r_dx, r_close, r_w, _ in self.all_rivals:
                    d_rival = float(np.clip(1.0 - r_close, 0.08, 0.95))
                    if abs(d - d_rival) < 0.20:
                        r_x = r_dx * (VIEW_W * 0.5) / near_half_w
                        r_clear = max(0.28, (r_w * VIEW_W * 0.65) / near_half_w)
                        dist_r = abs(x_car - r_x)
                        if dist_r < r_clear:
                            cost += ((r_clear - dist_r) ** 2) * 9.5

            if u == 0.0:
                straight_wall_pen = wall_pen_sum
            if cost < best_cost:
                best_cost = cost
                best_u = u

        return best_u, straight_wall_pen

    def _plan_from_dashes(self, road_mask, dash_cands, rays, motion, hud):
        y_base = int(VIEW_H * 0.64)
        y_top = int(VIEW_H * 0.36)
        y_span = float(y_base - y_top)

        near_half_w, edge_d_arr, l_norm, r_norm = self._sample_road_edges(road_mask, y_base, y_span)
        filtered = self._filter_dash_candidates(dash_cands, near_half_w, y_base, y_span)
        a, b, c, inliers = self._fit_centerline(filtered, rays, near_half_w)

        if self.dash_locked:
            for _, cx, cy, _, (bx, by, bw, bh) in inliers:
                cv2.rectangle(hud, (bx - 2, by - 2), (bx + bw + 2, by + bh + 2), (0, 165, 255), 2)
                cv2.circle(hud, (int(cx), int(cy)), 4, (0, 230, 255), -1)

        prev_lane = self.lane_pos
        self.pred_curv = 0.30 * self.pred_curv + 0.70 * float(np.clip(a, -1.4, 1.4))
        self.pred_heading = 0.30 * self.pred_heading + 0.70 * float(np.clip(b, -1.3, 1.3))
        self.pred_offset = 0.25 * self.pred_offset + 0.75 * float(np.clip(c, -1.2, 1.2))

        dash_at_nose = self.pred_curv * (0.08 ** 2) + self.pred_heading * 0.08 + self.pred_offset
        raw_lane = float(np.clip(-dash_at_nose, -1.15, 1.15))
        self.lane_pos = 0.25 * self.lane_pos + 0.75 * raw_lane
        self.lane_vel = float(np.clip(self.lane_pos - prev_lane, -0.5, 0.5))

        d_horizon = float(np.clip(0.52 + 0.32 * motion, 0.52, 0.84))
        eval_ds = np.linspace(0.08, d_horizon, 7)

        target_xs, left_bounds, right_bounds, curve_pts = [], [], [], []
        for d in eval_ds:
            xt = self.pred_curv * (d ** 2) + self.pred_heading * d + self.pred_offset
            target_xs.append(xt)
            left_bounds.append(float(np.interp(d, edge_d_arr, l_norm)))
            right_bounds.append(float(np.interp(d, edge_d_arr, r_norm)))
            yp = int(y_base - d * y_span)
            xp = int(np.clip(VIEW_W * 0.5 + xt * near_half_w, 10, VIEW_W - 10))
            curve_pts.append((xp, yp))

        if len(curve_pts) >= 2:
            line_col = (255, 255, 0) if self.dash_locked else (160, 180, 180)
            cv2.polylines(hud, [np.array(curve_pts, dtype=np.int32)], False, line_col, 2, cv2.LINE_AA)

        nose_dash_x = int(np.clip(VIEW_W * 0.5 + dash_at_nose * near_half_w, 10, VIEW_W - 10))
        cv2.line(hud, (VIEW_W // 2, y_base - 14), (VIEW_W // 2, y_base + 6), (255, 255, 255), 2)
        cv2.circle(hud, (nose_dash_x, y_base - 4), 6, (0, 255, 255), -1)

        best_u, straight_wall_pen = self._pick_steer_arc(
            eval_ds, target_xs, left_bounds, right_bounds, near_half_w
        )
        self.pred_steer = 0.20 * self.pred_steer + 0.80 * best_u
        self.prev_pred_steer = self.pred_steer
        self.pred_wall_risk = float(np.clip(straight_wall_pen / 3.5, 0.0, 1.0))

        win_pts = [(VIEW_W // 2, y_base)]
        for d in eval_ds:
            x_car = self.pred_steer * (d ** 1.40) * 1.05
            yp = int(y_base - d * y_span)
            xp = int(np.clip(VIEW_W * 0.5 + x_car * near_half_w, 10, VIEW_W - 10))
            win_pts.append((xp, yp))
        cv2.polylines(hud, [np.array(win_pts, dtype=np.int32)], False, (70, 255, 110), 3, cv2.LINE_AA)
        cv2.circle(hud, win_pts[-1], 5, (70, 255, 110), -1)

        left_wall = float(np.clip(max(1.0 - rays[0] / 0.45, 1.0 - rays[1] / 0.45, -self.lane_pos), 0.0, 1.0))
        right_wall = float(np.clip(max(1.0 - rays[4] / 0.45, 1.0 - rays[3] / 0.45, self.lane_pos), 0.0, 1.0))
        front_wall = float(np.clip(max(1.0 - rays[2] / 0.38, self.pred_wall_risk * 0.85), 0.0, 1.0))
        self.wall_proximity = (left_wall, front_wall, right_wall)

        l_col = (50, 60, 255) if self.lane_pos < -0.58 else (60, 220, 90)
        r_col = (50, 60, 255) if self.lane_pos > 0.58 else (60, 220, 90)
        cv2.rectangle(hud, (0, int(VIEW_H * 0.42)), (10, int(VIEW_H * 0.66)), l_col, -1)
        cv2.rectangle(hud, (VIEW_W - 10, int(VIEW_H * 0.42)), (VIEW_W, int(VIEW_H * 0.66)), r_col, -1)

    def _detect_rival(self, frame):
        if self.yolo is None:
            return 0.0, 0.0, 0.0, None
        if self.frame_idx % 2 == 0:
            with self._yolo_lock:
                if self._pending_frame is None:
                    self._pending_frame = frame.copy()
                    self._yolo_event.set()
        return self.cached_rival

    def _draw_overlay(self, hud, rival_close, bbox, motion):
        info = self.rival_info
        for _, _, _, r_box in self.all_rivals:
            if r_box != bbox:
                x1, y1, x2, y2 = r_box
                cv2.rectangle(hud, (x1, y1), (x2, y2), (160, 160, 80), 1)

        if bbox is not None:
            x1, y1, x2, y2 = bbox
            st = info["state"]
            box_col = (50, 90, 255) if st == "CLOSING" else ((0, 220, 255) if st == "DRAFTING" else (255, 220, 0))
            cv2.rectangle(hud, (x1, y1), (x2, y2), box_col, 2)
            cv2.putText(
                hud,
                f"{st} dV:{info['closing_speed']:+.2f} D:{rival_close:.2f}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                box_col,
                2,
                cv2.LINE_AA,
            )

        if self.dash_locked:
            dash_lbl = f"DASH({self.dash_count})"
        elif self.dash_miss_frames <= 10:
            dash_lbl = "GAP-HOLD"
        else:
            dash_lbl = "SEARCH"

        pos_lbl = "LEFT" if self.lane_pos < -0.15 else ("RIGHT" if self.lane_pos > 0.15 else "CENTER")
        cv2.putText(
            hud,
            f"{dash_lbl} | {pos_lbl}({self.lane_pos:+.2f}) | MPC:{self.pred_steer:+.2f} | Spd:{motion:.2f}",
            (16, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )

    def analyze(self, frame, v_bias=0):
        if frame.shape[1] != VIEW_W or frame.shape[0] != VIEW_H:
            frame = cv2.resize(frame, (VIEW_W, VIEW_H))

        self.frame_idx += 1
        hud = frame.copy()

        road_mask, raw_road_mask, hsv, gray = self._asphalt_masks(frame, v_bias=v_bias)
        motion = self._estimate_motion(frame)
        rays = self._cast_rays(road_mask, hud)
        rival_dx, rival_close, rival_seen, bbox = self._detect_rival(frame)

        dash_cands = self._detect_center_dashes(hsv, gray, raw_road_mask, v_bias)
        self._plan_from_dashes(road_mask, dash_cands, rays, motion, hud)
        self._draw_overlay(hud, rival_close, bbox, motion)

        obs = np.array(rays + [rival_dx, rival_close, rival_seen, motion], dtype=np.float32)
        return obs, hud
