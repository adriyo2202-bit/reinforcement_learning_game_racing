import base64
from collections import deque
import os
import sys
import time
import traceback

import cv2
import numpy as np
from playwright.sync_api import sync_playwright
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from vision import TrackVision, VIEW_H, VIEW_W, crop_to_game, find_game_rect

torch.set_num_threads(2)

GAME_URL = "https://poki.com/en/g/speedway-racing"
BRAIN_FILE = "my_vision_brain.pt"
BEST_BRAIN_FILE = "my_vision_brain_best.pt"
MEMORY_FILE = "vision_memory.npz"
RACE_MODE = "--race" in sys.argv

ACTION_NAMES = ["GAS", "GAS+LEFT", "GAS+RIGHT", "BRAKE", "COAST"]
SHORT_ACTIONS = ["G", "L", "R", "B", "-"]
KEY_MAP = {
    0: {"w"},
    1: {"w", "a"},
    2: {"w", "d"},
    3: {"s"},
    4: set(),
}

IMG_W, IMG_H = 80, 48
MAX_MEMORY = 320
TRAIN_EVERY_NEW = 18
RANK_KEYS = {ord(str(d)) for d in range(1, 7)}


class VisionDriverNet(nn.Module):
    def __init__(self, vec_dim=14, num_actions=5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Linear(48 * 3 * 5, 64),
            nn.ReLU(inplace=True),
        )
        self.vec_net = nn.Sequential(
            nn.Linear(vec_dim, 48),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 48, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_actions),
        )
        # Auxiliary head predicting [wall_left, wall_front, wall_right] from road pixels
        self.wall_head = nn.Linear(64, 3)

    def forward_with_wall(self, img, vec):
        img_feat = self.cnn(img)
        vec_feat = self.vec_net(vec)
        action_logits = self.head(torch.cat([img_feat, vec_feat], dim=1))
        wall_logits = self.wall_head(img_feat)
        return action_logits, wall_logits

    def forward(self, img, vec):
        action_logits, _ = self.forward_with_wall(img, vec)
        return action_logits


def crop_ai_view(frame):
    crop = frame[int(VIEW_H * 0.30):int(VIEW_H * 0.78), :]
    resized = cv2.resize(crop, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def imgs_to_tensor(img_list):
    arr = np.stack(img_list, axis=0)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)


def coach_action(obs, lane_pos=0.0):
    fl, ml, c, mr, fr = obs[:5]
    rival_dx, rival_close, rival_seen, _ = obs[5:]

    left_open = 0.45 * fl + 0.55 * ml
    right_open = 0.45 * fr + 0.55 * mr

    if rival_seen > 0.5 and rival_close > 0.25 and abs(rival_dx) < 0.32:
        if rival_dx <= 0.0 and right_open > 0.22:
            return 2
        if rival_dx > 0.0 and left_open > 0.22:
            return 1
        return 1 if left_open >= right_open else 2

    if lane_pos < -0.14:
        return 2
    if lane_pos > 0.14:
        return 1

    diff = left_open - right_open
    if c < 0.65 or min(ml, c, mr) < 0.45 or abs(diff) > 0.12:
        if diff > 0.03:
            return 1
        if diff < -0.03:
            return 2

    return 0


def train_live(model, optimizer, mem_imgs, mem_vecs, mem_y, mem_bad, epochs=6):
    if len(mem_y) < 12:
        return 0.0

    imgs_slice = mem_imgs[-MAX_MEMORY:]
    vecs_arr = np.array(mem_vecs[-MAX_MEMORY:], dtype=np.float32)
    y_arr = np.array(mem_y[-MAX_MEMORY:], dtype=np.int64)
    bad_arr = np.array(mem_bad[-MAX_MEMORY:], dtype=np.int64)

    counts = np.bincount(y_arr, minlength=5).astype(np.float32)
    weights = np.ones(5, dtype=np.float32)
    present = counts > 0
    weights[present] = len(y_arr) / (counts[present] * present.sum())
    weights = np.clip(weights, 0.5, 4.0)

    imgs_t = imgs_to_tensor(imgs_slice)
    vecs_t = torch.from_numpy(vecs_arr)
    y_t = torch.from_numpy(y_arr)
    bad_t = torch.from_numpy(bad_arr)

    loader = DataLoader(TensorDataset(imgs_t, vecs_t, y_t, bad_t), batch_size=32, shuffle=True)
    ce_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))

    model.train()
    for _ in range(epochs):
        for b_img, b_vec, b_y, b_bad in loader:
            optimizer.zero_grad()
            logits = model(b_img, b_vec)
            loss = ce_fn(logits, b_y)

            # Push down probability of the action that led to a mistake
            neg_mask = (b_bad >= 0) & (b_bad != b_y)
            if neg_mask.any():
                probs = torch.softmax(logits[neg_mask], dim=-1)
                bad_p = probs.gather(1, b_bad[neg_mask].unsqueeze(1)).squeeze(1)
                unlearn_loss = -torch.log(torch.clamp(1.0 - bad_p, min=1e-3)).mean()
                loss = loss + 0.35 * unlearn_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()

    with torch.no_grad():
        preds = model(imgs_t, vecs_t).argmax(dim=-1).numpy()
        acc = float((preds == y_arr).mean()) * 100.0

    torch.save(model.state_dict(), BRAIN_FILE)
    np.savez(MEMORY_FILE, imgs=np.stack(imgs_slice, axis=0), vecs=vecs_arr, y=y_arr, bad=bad_arr)
    return acc


def draw_ai_mind_hud(hud, ai_rgb, probs, action_idx, trail, status_color, lesson_msg, bottom_text):
    pip = cv2.cvtColor(cv2.resize(ai_rgb, (160, 96), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
    x0, y0 = VIEW_W - 172, 12
    hud[y0:y0 + 96, x0:x0 + 160] = pip
    cv2.rectangle(hud, (x0 - 2, y0 - 2), (x0 + 162, y0 + 98), status_color, 2)
    cv2.putText(
        hud, "CNN VIEW", (x0, y0 + 114),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, status_color, 1, cv2.LINE_AA,
    )

    cv2.rectangle(hud, (10, 38), (195, 166), (18, 18, 18), -1)
    for i, name in enumerate(ACTION_NAMES[:4]):
        y = 56 + i * 22
        bar_w = int(float(probs[i]) * 95)
        bar_col = (80, 235, 130) if i == action_idx else (130, 140, 150)
        cv2.putText(
            hud, f"{name[:9]:9s}", (16, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 225, 225), 1, cv2.LINE_AA,
        )
        cv2.rectangle(hud, (92, y - 10), (92 + bar_w, y), bar_col, -1)

    trail_str = " ".join(trail) if trail else "-"
    cv2.putText(
        hud, f"Moves: {trail_str}", (16, 156),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 90), 1, cv2.LINE_AA,
    )

    if lesson_msg:
        cv2.rectangle(hud, (210, 42), (VIEW_W - 185, 72), (25, 25, 40), -1)
        cv2.putText(
            hud, lesson_msg, (220, 62),
            cv2.FONT_HERSHEY_SIMPLEX, 0.47, status_color, 2, cv2.LINE_AA,
        )

    cv2.rectangle(hud, (0, VIEW_H - 36), (VIEW_W, VIEW_H), (18, 18, 18), -1)
    cv2.putText(
        hud, bottom_text, (12, VIEW_H - 11),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 235, 130), 2, cv2.LINE_AA,
    )


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return [], [], [], []
    data = np.load(MEMORY_FILE)
    return list(data["imgs"]), list(data["vecs"]), list(data["y"]), list(data["bad"])


def save_rank_checkpoint(model, rank):
    rank_path = f"vision_brain_rank_{rank}.pt"
    torch.save(model.state_dict(), rank_path)
    torch.save(model.state_dict(), BEST_BRAIN_FILE)
    print(f"\nSaved rank {rank} checkpoint to {rank_path} and {BEST_BRAIN_FILE}")


def main():
    model = VisionDriverNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    mem_imgs, mem_vecs, mem_y, mem_bad = load_memory()

    load_path = BEST_BRAIN_FILE if (RACE_MODE and os.path.exists(BEST_BRAIN_FILE)) else BRAIN_FILE
    if os.path.exists(load_path):
        model.load_state_dict(torch.load(load_path, map_location="cpu", weights_only=True), strict=False)
        print(f"Loaded {load_path} ({len(mem_y)} saved samples)")
    else:
        print("Starting fresh VisionDriverNet")
    model.eval()

    vision = TrackVision()
    held_keys = set()
    recent_episode = deque(maxlen=12)
    motion_hist = deque(maxlen=12)
    action_trail = deque(maxlen=6)
    self_action_trace = np.zeros(5, dtype=np.float32)

    prev_full_gray = None
    frozen_frames = 0
    stuck_frames = 0
    wall_scrape_frames = 0
    clean_streak = 0
    impact_cooldown = 0
    guard_cooldown = 0
    crashes = 0
    lessons_since_train = 0
    train_acc = 0.0
    lesson_msg = ""
    lesson_timer = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = context.new_page()
        cdp = context.new_cdp_session(page)
        page.goto(GAME_URL)

        def set_keys(target):
            for k in list(held_keys - target):
                page.keyboard.up(k)
                held_keys.remove(k)
            for k in list(target - held_keys):
                page.keyboard.down(k)
                held_keys.add(k)

        input(
            "\n1. Start a race in the browser.\n"
            "2. Click inside the game canvas so it gets keyboard focus.\n"
            "3. Press Enter here to start.\n"
            "   Keys on HUD window: W/A/S/D live correction | 1-6 save checkpoint | Q quit\n"
        )
        page.bring_to_front()
        game_rect = find_game_rect(page)
        print(
            f"Game crop: x={game_rect['x']}, y={game_rect['y']}, "
            f"w={game_rect['w']}, h={game_rect['h']}"
        )

        frame_counter = 0
        try:
            while True:
                frame_counter += 1
                if frame_counter % 120 == 0:
                    game_rect = find_game_rect(page)

                res = cdp.send(
                    "Page.captureScreenshot",
                    {"format": "jpeg", "quality": 45, "optimizeForSpeed": True},
                )
                raw = base64.b64decode(res["data"])
                raw_frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if raw_frame is None:
                    continue
                frame = crop_to_game(raw_frame, game_rect)

                obs, hud = vision.analyze(frame)
                lane_pos = vision.lane_pos
                ai_rgb = crop_ai_view(frame)
                vec = np.concatenate([obs, self_action_trace]).astype(np.float32)

                full_gray = cv2.cvtColor(cv2.resize(frame, (160, 100)), cv2.COLOR_BGR2GRAY)
                full_diff = float(np.mean(cv2.absdiff(full_gray, prev_full_gray))) if prev_full_gray is not None else 5.0
                prev_full_gray = full_gray
                frozen_frames = frozen_frames + 1 if full_diff < 1.2 else 0

                with torch.no_grad():
                    logits = model(imgs_to_tensor([ai_rgb]), torch.from_numpy(vec).unsqueeze(0))
                    probs = torch.softmax(logits, dim=-1)[0].numpy()
                    ai_action = int(np.argmax(probs))
                    conf = float(probs[ai_action]) * 100.0

                if frozen_frames >= 18:
                    set_keys(set())
                    stuck_frames = 0
                    wall_scrape_frames = 0
                    recent_episode.clear()
                    draw_ai_mind_hud(
                        hud, ai_rgb, probs, ai_action, action_trail,
                        (255, 200, 60),
                        "STATIC SCREEN - PAUSED",
                        f"STANDBY | Samples: {len(mem_y)} | 1-6 save | Q quit",
                    )
                    cv2.imshow("Speedway AI", hud)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key in RANK_KEYS:
                        save_rank_checkpoint(model, chr(key))
                    continue

                ideal_action = coach_action(obs, lane_pos=lane_pos)
                action_to_run = ideal_action if (not RACE_MODE and len(mem_y) < 20) else ai_action

                self_action_trace *= 0.65
                self_action_trace[action_to_run] += 0.35
                action_trail.append(SHORT_ACTIONS[action_to_run])

                target_keys = set(KEY_MAP[action_to_run])
                nitro_ready = RACE_MODE or (len(mem_y) >= 200 and train_acc >= 85.0)
                if (
                    nitro_ready
                    and action_to_run == 0
                    and obs[2] > 0.78
                    and min(obs[1], obs[3]) > 0.48
                    and not (obs[7] > 0.5 and obs[6] > 0.25)
                ):
                    target_keys.add("Space")

                # Short lift-and-steer guard when dangerously close to a wall
                wall_guard = False
                min_f = float(min(obs[1], obs[2], obs[3]))
                motion = float(obs[8])
                if guard_cooldown > 0:
                    guard_cooldown -= 1
                if guard_cooldown == 0 and motion > 0.12 and (obs[2] < 0.20 or min_f < 0.14):
                    wall_guard = True
                    guard_cooldown = 6
                    steer_key = "a" if (obs[0] + obs[1]) >= (obs[3] + obs[4]) else "d"
                    set_keys({steer_key})
                    page.wait_for_timeout(85)
                    target_keys = {"w", steer_key}

                set_keys(target_keys)
                page.wait_for_timeout(35)

                avg_motion = float(np.mean(motion_hist)) if len(motion_hist) >= 6 else motion
                status_color = (80, 235, 130)

                if not RACE_MODE:
                    recent_episode.append((ai_rgb.copy(), vec.copy(), action_to_run, obs.copy()))

                    if motion > 0.16 and min_f > 0.38 and action_to_run in (0, 1, 2):
                        clean_streak += 1
                        if clean_streak % 4 == 0 and ai_action == ideal_action:
                            mem_imgs.append(ai_rgb.copy())
                            mem_vecs.append(vec.copy())
                            mem_y.append(action_to_run)
                            mem_bad.append(-1)
                            lessons_since_train += 1
                    else:
                        clean_streak = 0

                    if ai_action != ideal_action and (
                        min_f < 0.48
                        or obs[2] < 0.64
                        or abs(lane_pos) > 0.22
                        or (obs[7] > 0.5 and obs[6] > 0.25)
                        or ai_action in (3, 4)
                        or len(mem_y) < 35
                    ):
                        mem_imgs.append(ai_rgb.copy())
                        mem_vecs.append(vec.copy())
                        mem_y.append(ideal_action)
                        mem_bad.append(ai_action)
                        lessons_since_train += 1
                        status_color = (0, 190, 255)

                    stuck_frames = stuck_frames + 1 if motion < 0.13 else max(0, stuck_frames - 1)
                    wall_scrape_frames = wall_scrape_frames + 1 if min_f < 0.18 else max(0, wall_scrape_frames - 1)
                    sudden_impact = (
                        len(motion_hist) >= 6
                        and avg_motion > 0.24
                        and motion < avg_motion * 0.45
                        and (min_f < 0.38 or (obs[7] > 0.5 and obs[6] > 0.42))
                    )
                    motion_hist.append(motion)
                    if impact_cooldown > 0:
                        impact_cooldown -= 1

                    crash_reason = None
                    if impact_cooldown == 0:
                        if stuck_frames >= 7:
                            crash_reason = "STUCK"
                        elif wall_scrape_frames >= 4:
                            crash_reason = "WALL"
                        elif sudden_impact:
                            crash_reason = "IMPACT"

                    if crash_reason is not None:
                        crashes += 1
                        impact_cooldown = 16
                        last_bad_act = action_to_run
                        last_fix_act = ideal_action

                        for past_img, past_vec, past_act, past_obs in recent_episode:
                            fix = coach_action(past_obs, lane_pos=lane_pos)
                            if fix == past_act and past_obs[2] < 0.45:
                                fix = 1 if (past_obs[0] + past_obs[1]) >= (past_obs[3] + past_obs[4]) else 2
                            last_bad_act, last_fix_act = past_act, fix
                            for _ in range(2):
                                mem_imgs.append(past_img)
                                mem_vecs.append(past_vec)
                                mem_y.append(fix)
                                mem_bad.append(past_act)

                        train_acc = train_live(model, optimizer, mem_imgs, mem_vecs, mem_y, mem_bad, epochs=8)
                        lessons_since_train = 0
                        lesson_msg = f"{crash_reason}: {ACTION_NAMES[last_bad_act]} -> {ACTION_NAMES[last_fix_act]}"
                        lesson_timer = 28
                        status_color = (60, 70, 255)
                        print(
                            f"\n[crash {crashes} {crash_reason}] {ACTION_NAMES[last_bad_act]} -> "
                            f"{ACTION_NAMES[last_fix_act]} | mem {len(mem_y)} | acc {train_acc:.1f}%"
                        )

                        steer_right = (obs[0] + obs[1]) < (obs[3] + obs[4])
                        if crash_reason == "STUCK":
                            set_keys({"s", "d"} if steer_right else {"s", "a"})
                            time.sleep(0.55)
                            set_keys({"w"})
                            time.sleep(0.25)
                            stuck_frames = 0
                            motion_hist.clear()
                            vision.prev_gray = None
                        else:
                            set_keys({"d"} if steer_right else {"a"})
                            time.sleep(0.28)
                            wall_scrape_frames = 0
                        recent_episode.clear()

                    elif lessons_since_train >= TRAIN_EVERY_NEW:
                        train_acc = train_live(model, optimizer, mem_imgs, mem_vecs, mem_y, mem_bad, epochs=5)
                        lessons_since_train = 0
                        print(
                            f"\rmem {len(mem_y):4d} | acc {train_acc:5.1f}% | "
                            f"crashes {crashes} | spd {motion:.2f}",
                            end="",
                            flush=True,
                        )

                if lesson_timer > 0:
                    lesson_timer -= 1
                else:
                    lesson_msg = ""

                mode_txt = "RACE" if RACE_MODE else f"TRAIN ({train_acc:.0f}%)"
                nitro_txt = " [LIFT]" if wall_guard else ("+NITRO" if "Space" in target_keys else "")
                bottom_text = (
                    f"{mode_txt} | {ACTION_NAMES[action_to_run]}{nitro_txt} ({conf:.0f}%) | "
                    f"Samples: {len(mem_y)} | Crashes: {crashes}"
                )
                draw_ai_mind_hud(hud, ai_rgb, probs, action_to_run, action_trail, status_color, lesson_msg, bottom_text)

                cv2.imshow("Speedway AI", hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

                live_nudge = {ord("w"): 0, ord("a"): 1, ord("d"): 2, ord("s"): 3}.get(key)
                if live_nudge is not None and not RACE_MODE:
                    for past_img, past_vec, past_act, _ in list(recent_episode)[-5:]:
                        mem_imgs.append(past_img)
                        mem_vecs.append(past_vec)
                        mem_y.append(live_nudge)
                        mem_bad.append(past_act)
                    train_acc = train_live(model, optimizer, mem_imgs, mem_vecs, mem_y, mem_bad, epochs=6)
                    lesson_msg = f"Manual override -> {ACTION_NAMES[live_nudge]}"
                    lesson_timer = 24
                    print(f"\n[override] {ACTION_NAMES[live_nudge]} | acc {train_acc:.1f}%")

                if key in RANK_KEYS:
                    save_rank_checkpoint(model, chr(key))
        except KeyboardInterrupt:
            pass
        except Exception:
            traceback.print_exc()
        finally:
            if not RACE_MODE and len(mem_y) >= 12:
                train_live(model, optimizer, mem_imgs, mem_vecs, mem_y, mem_bad, epochs=4)
            try:
                set_keys(set())
            except Exception:
                pass
            vision.close()
            cv2.destroyAllWindows()
            try:
                browser.close()
            except Exception:
                pass
            print(f"\nSaved {BRAIN_FILE} ({len(mem_y)} samples)")


if __name__ == "__main__":
    main()
