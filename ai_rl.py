import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import base64
from collections import deque
import copy
import queue
import threading
import time
import traceback

import cv2
import numpy as np
from playwright.sync_api import Error as PlaywrightError, sync_playwright
import torch
import torch.nn as nn

from ai_drive import (
    ACTION_NAMES,
    BEST_BRAIN_FILE,
    BRAIN_FILE,
    GAME_URL,
    RANK_KEYS,
    SHORT_ACTIONS,
    VisionDriverNet,
    crop_ai_view,
    draw_ai_mind_hud,
    imgs_to_tensor,
)
from vision import TrackVision, VIEW_H, VIEW_W

torch.set_num_threads(1)
cv2.setNumThreads(1)

RL_BRAIN_FILE = "my_vision_brain_rl.pt"
CRITIC_FILE = "my_vision_critic_rl.pt"

ROLLOUT_LEN = 32
GAMMA = 0.94
GAE_LAMBDA = 0.92
CLIP_EPS = 0.20
PPO_EPOCHS = 3
ACTOR_LR = 2.5e-4
CRITIC_LR = 1e-3
KL_COEF = 0.035

KEY_SCHEMES = {
    "ARROWS": {
        "up": "ArrowUp",
        "down": "ArrowDown",
        "left": "ArrowLeft",
        "right": "ArrowRight",
        "nitro": "Space",
    },
    "WASD": {
        "up": "w",
        "down": "s",
        "left": "a",
        "right": "d",
        "nitro": "Space",
    },
}

BROWSER_ARGS = [
    "--force-device-scale-factor=1",
    "--ignore-gpu-blocklist",
    "--enable-webgl",
    "--enable-gpu-rasterization",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-extensions",
]

SHORT_KEY_NAMES = {
    "ArrowUp": "UP", "w": "W",
    "ArrowDown": "DOWN", "s": "S",
    "ArrowLeft": "LEFT", "a": "A",
    "ArrowRight": "RIGHT", "d": "D",
    "Space": "NITRO",
}


def atomic_save(state_dict, path):
    tmp = f"{path}.tmp"
    torch.save(state_dict, tmp)
    os.replace(tmp, path)


class CriticNet(nn.Module):
    def __init__(self, vec_dim=14):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Linear(24 * 3 * 5, 48),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(48 + vec_dim, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, 1),
        )

    def forward(self, img, vec):
        return self.head(torch.cat([self.cnn(img), vec], dim=1)).squeeze(-1)


def compute_overtake_assist(obs, wall_prox, pred_curv, rival_info):
    if not rival_info["seen"]:
        return None

    c = float(obs[2])
    lw, fw, rw = wall_prox
    dx = rival_info["dx"]
    close = rival_info["close"]
    closing_spd = rival_info["closing_speed"]
    lat_vel = rival_info["lat_vel"]

    if abs(dx) < 0.22 and (close > 0.42 or (close > 0.28 and closing_spd > 0.22)):
        if lw > 0.58 and rw > 0.58:
            return "SPEED_MATCH"

    if (
        abs(pred_curv) < 0.30
        and 0.22 <= abs(dx) <= 0.62
        and close > 0.25
        and c > 0.54
        and fw < 0.40
        and rival_info["state"] != "PASSING_US"
    ):
        drifting_at_us = (dx < 0 and lat_vel > 0.18) or (dx > 0 and lat_vel < -0.18)
        if not drifting_at_us:
            return "SURPASS_NITRO"

    return None


def compute_rl_reward(
    obs, pred_steer, pred_wall_risk, lane_pos, rival_info, action, crash_reason, passed_rival
):
    c = obs[2]
    rival_dx, rival_close, rival_seen, motion = obs[5:]

    path_align = max(0.0, 1.0 - abs(pred_steer) / 0.75)
    center_bonus = max(0.0, 1.0 - abs(lane_pos) / 0.55)
    reward = (motion * 1.50) + (c * 0.40) + (path_align * 0.45) + (center_bonus * 0.65) - (0.80 * pred_wall_risk)

    if lane_pos < -0.22:
        reward += 0.45 if action == 2 else (-1.3 if action == 1 else 0.0)
    elif lane_pos > 0.22:
        reward += 0.45 if action == 1 else (-1.3 if action == 2 else 0.0)
    elif abs(pred_steer) < 0.10 and action == 0:
        reward += 0.25

    if abs(lane_pos) > 0.55:
        reward -= 1.6 * (abs(lane_pos) - 0.55)
    if action in (3, 4) and c > 0.45:
        reward -= 0.45

    if rival_seen > 0.5 and rival_close > 0.32 and abs(rival_dx) < 0.18 and rival_info["closing_speed"] > 0.08:
        reward -= 1.0
    if passed_rival and crash_reason is None:
        reward += 2.0

    penalties = {"WALL": -3.8, "IMPACT": -4.5, "STUCK": -6.0}
    if crash_reason in penalties:
        reward = penalties[crash_reason]

    return float(reward)


def ppo_update(actor, critic, anchor_actor, actor_opt, critic_opt, rollout, next_val, crashed):
    if len(rollout) < 4:
        return 0.0

    imgs = [r[0] for r in rollout]
    vecs = np.array([r[1] for r in rollout], dtype=np.float32)
    actions = torch.tensor([r[2] for r in rollout], dtype=torch.long)
    old_log_probs = torch.tensor([r[3] for r in rollout], dtype=torch.float32)
    rewards = [r[4] for r in rollout]
    dones = [r[5] for r in rollout]
    values = [r[6] for r in rollout]
    wall_targets = torch.tensor(np.array([r[7] for r in rollout], dtype=np.float32))

    advantages = []
    gae = 0.0
    nv = 0.0 if crashed else float(next_val)
    for t in reversed(range(len(rollout))):
        mask = 0.0 if dones[t] else 1.0
        delta = rewards[t] + GAMMA * nv * mask - values[t]
        gae = delta + GAMMA * GAE_LAMBDA * mask * gae
        advantages.append(gae)
        nv = values[t]
    advantages.reverse()

    adv_t = torch.tensor(advantages, dtype=torch.float32)
    returns_t = adv_t + torch.tensor(values, dtype=torch.float32)
    if not crashed and len(adv_t) >= 16 and adv_t.std() > 0.25:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
    adv_t = torch.clamp(adv_t, -5.0, 3.0)

    imgs_t = imgs_to_tensor(imgs)
    vecs_t = torch.from_numpy(vecs)
    value_loss_fn = nn.SmoothL1Loss()
    wall_loss_fn = nn.BCEWithLogitsLoss()

    actor.train()
    critic.train()
    for _ in range(PPO_EPOCHS):
        logits, wall_logits = actor.forward_with_wall(imgs_t, vecs_t)
        dist = torch.distributions.Categorical(logits=logits)
        ratio = torch.exp(dist.log_prob(actions) - old_log_probs)

        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_t
        actor_loss = -torch.min(surr1, surr2).mean() - 0.015 * dist.entropy().mean()
        actor_loss = actor_loss + 0.35 * wall_loss_fn(wall_logits, wall_targets)

        if anchor_actor is not None:
            with torch.no_grad():
                anchor_probs = torch.softmax(anchor_actor(imgs_t, vecs_t), dim=-1)
            curr_log_probs = torch.log_softmax(logits, dim=-1)
            kl = torch.sum(
                anchor_probs * (torch.log(anchor_probs + 1e-8) - curr_log_probs),
                dim=-1,
            ).mean()
            actor_loss = actor_loss + KL_COEF * kl

        actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        actor_opt.step()

        critic_loss = value_loss_fn(critic(imgs_t, vecs_t), returns_t)
        critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        critic_opt.step()
        time.sleep(0.015)

    actor.eval()
    critic.eval()
    return float(np.mean(rewards))


class AsyncPPOTrainer:
    def __init__(self, live_actor, live_critic, use_anchor):
        self.train_actor = copy.deepcopy(live_actor)
        self.train_critic = copy.deepcopy(live_critic)
        self.anchor_actor = copy.deepcopy(live_actor).eval() if use_anchor else None
        self.actor_opt = torch.optim.Adam(self.train_actor.parameters(), lr=ACTOR_LR)
        self.critic_opt = torch.optim.Adam(self.train_critic.parameters(), lr=CRITIC_LR)

        self._queue = queue.Queue(maxsize=2)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._shared = {
            "actor_weights": None,
            "critic_weights": None,
            "updates": 0,
            "last_avg_r": 0.0,
            "best_avg_r": 0.75,
            "banner": "",
        }
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, batch, next_val, crashed, crash_label=""):
        if len(batch) < 4:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait((batch, next_val, crashed, crash_label))
        except queue.Full:
            pass

    def sync_into(self, live_actor, live_critic):
        with self._lock:
            if self._shared["actor_weights"] is not None:
                live_actor.load_state_dict(self._shared["actor_weights"])
                self._shared["actor_weights"] = None
            if self._shared["critic_weights"] is not None:
                live_critic.load_state_dict(self._shared["critic_weights"])
                self._shared["critic_weights"] = None
            banner = self._shared["banner"]
            self._shared["banner"] = ""
            return self._shared["updates"], self._shared["last_avg_r"], banner

    def stop_and_save(self):
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)
        atomic_save(self.train_actor.state_dict(), RL_BRAIN_FILE)
        atomic_save(self.train_critic.state_dict(), CRITIC_FILE)
        return self._shared["updates"]

    def _run(self):
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                break

            batch, next_val, crashed, crash_label = item
            avg_r = ppo_update(
                self.train_actor,
                self.train_critic,
                self.anchor_actor,
                self.actor_opt,
                self.critic_opt,
                batch,
                next_val,
                crashed,
            )

            actor_sd = copy.deepcopy(self.train_actor.state_dict())
            critic_sd = copy.deepcopy(self.train_critic.state_dict())

            with self._lock:
                self._shared["updates"] += 1
                upd = self._shared["updates"]
                self._shared["last_avg_r"] = avg_r
                self._shared["actor_weights"] = actor_sd
                self._shared["critic_weights"] = critic_sd

                if not crashed and avg_r > self._shared["best_avg_r"]:
                    self._shared["best_avg_r"] = avg_r
                    self.anchor_actor = copy.deepcopy(self.train_actor).eval()
                    atomic_save(actor_sd, BEST_BRAIN_FILE)
                    self._shared["banner"] = f"New best checkpoint (avg R: {avg_r:+.2f})"
                    print(f"\n[best] saved {BEST_BRAIN_FILE} (avg R: {avg_r:+.2f})")
                elif crashed:
                    self._shared["banner"] = f"Crash update #{upd} ({crash_label})"
                    print(f"\n[upd {upd} {crash_label}] avg R: {avg_r:+.2f}")
                else:
                    print(
                        f"\rupd {upd:3d} | R {avg_r:+.2f} | best {self._shared['best_avg_r']:+.2f}",
                        end="",
                        flush=True,
                    )

            if crashed or (upd % 3 == 0):
                atomic_save(actor_sd, RL_BRAIN_FILE)
                atomic_save(critic_sd, CRITIC_FILE)


def draw_steering_gauge(hud, cmd_u, stage, held_keys, scheme_name, auto_cal, recentering=False):
    gx1, gx2, gy = 210, 590, VIEW_H - 54
    mid = (gx1 + gx2) // 2
    half_w = (gx2 - gx1) // 2

    cv2.rectangle(hud, (gx1 - 6, gy - 14), (gx2 + 6, gy + 14), (18, 18, 18), -1)
    cv2.line(hud, (mid, gy - 11), (mid, gy + 11), (130, 130, 130), 1)

    fill_x = int(mid + np.clip(cmd_u, -1.0, 1.0) * half_w)
    if recentering:
        bar_col = (0, 235, 255)
    elif stage <= 1:
        bar_col = (80, 235, 130)
    elif stage == 2:
        bar_col = (0, 210, 255)
    else:
        bar_col = (60, 110, 255)
    cv2.rectangle(hud, (min(mid, fill_x), gy - 7), (max(mid, fill_x), gy + 7), bar_col, -1)

    held_str = "+".join(SHORT_KEY_NAMES.get(k, k) for k in sorted(held_keys)) if held_keys else "NONE"
    mode_str = "RECENTER" if recentering else ("AUTO" if auto_cal else "FIXED")
    cv2.putText(
        hud, f"STG:{stage} | {scheme_name}:{held_str} | {mode_str}",
        (gx1, gy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, bar_col, 1, cv2.LINE_AA,
    )


def handle_hotkey(key, state, live_actor, set_keys):
    if key == ord("q"):
        return False, ""
    if key == ord("k"):
        set_keys(set())
        state["scheme"] = "WASD" if state["scheme"] == "ARROWS" else "ARROWS"
        return True, f"Keys -> {state['scheme']}"
    if key == ord("h"):
        state["lite_hud"] = not state["lite_hud"]
        return True, "HUD -> lite" if state["lite_hud"] else "HUD -> full"
    if key == ord("c"):
        state["auto_cal"] = not state["auto_cal"]
        return True, f"Auto-cal -> {'on' if state['auto_cal'] else 'off'}"
    if key == ord("["):
        state["steer_gain"] = max(0.40, round(state["steer_gain"] - 0.10, 2))
        return True, f"Gain -> {state['steer_gain']:.2f}"
    if key == ord("]"):
        state["steer_gain"] = min(1.80, round(state["steer_gain"] + 0.10, 2))
        return True, f"Gain -> {state['steer_gain']:.2f}"
    if key == ord("-"):
        state["v_bias"] = max(-24, state["v_bias"] - 4)
        return True, f"Mask bias -> {state['v_bias']:+d}"
    if key == ord("="):
        state["v_bias"] = min(24, state["v_bias"] + 4)
        return True, f"Mask bias -> {state['v_bias']:+d}"
    if key in RANK_KEYS:
        rank = chr(key)
        sd = live_actor.state_dict()
        atomic_save(sd, f"rl_brain_rank_{rank}.pt")
        atomic_save(sd, BEST_BRAIN_FILE)
        print(f"\nSaved rank {rank} RL checkpoint to {BEST_BRAIN_FILE}")
    return True, ""


def apply_steering(page, set_keys, keys, cmd_u, obs, motion, lane_pos, pred_curv, pred_steer, pred_wall_risk,
                   overtake_flag, recentering, updates, last_avg_r):
    k_up, k_left, k_right, k_nitro = keys["up"], keys["left"], keys["right"], keys["nitro"]
    rival_seen, rival_close = obs[7], obs[6]

    tag = " [RECENTER]" if recentering else (f" [{overtake_flag}]" if overtake_flag else "")
    mag = abs(cmd_u)

    if overtake_flag == "SPEED_MATCH":
        set_keys(set())
        page.wait_for_timeout(55)
        set_keys({k_up})
        return 0, 4, tag

    if mag < 0.08:
        target_keys = {k_up}
        can_nitro = (
            updates >= 20
            and last_avg_r > 0.75
            and abs(lane_pos) < 0.30
            and abs(pred_curv) < 0.20
            and pred_wall_risk < 0.10
            and obs[2] > 0.76
            and not (rival_seen > 0.5 and rival_close > 0.25)
        )
        if not recentering and (overtake_flag == "SURPASS_NITRO" or can_nitro):
            target_keys.add(k_nitro)
        set_keys(target_keys)
        page.wait_for_timeout(12)
        return 0, 0, tag

    steer_key = k_left if cmd_u < 0 else k_right
    dir_lbl = "L" if cmd_u < 0 else "R"
    executed_action = 1 if cmd_u < 0 else 2

    if mag < 0.22:
        set_keys({k_up, steer_key})
        page.wait_for_timeout(28)
        set_keys({k_up})
        return 1, executed_action, tag or f" [TRIM-{dir_lbl}]"

    if mag < 0.48:
        set_keys({k_up, steer_key})
        page.wait_for_timeout(52)
        set_keys({k_up})
        return 2, executed_action, tag or f" [TURN-{dir_lbl}]"

    if mag < 0.80 and obs[2] >= 0.22:
        set_keys({k_up, steer_key})
        if abs(lane_pos) > 0.55 or abs(pred_steer) > 0.58:
            page.wait_for_timeout(18)
            return 3, executed_action, tag or f" [HOLD-{dir_lbl}]"
        page.wait_for_timeout(72)
        set_keys({k_up})
        return 3, executed_action, tag or f" [FIRM-{dir_lbl}]"

    if motion > 0.22:
        set_keys({steer_key})
        page.wait_for_timeout(40)
    set_keys({k_up, steer_key})
    page.wait_for_timeout(18)
    return 4, executed_action, tag or f" [SAVE-{dir_lbl}]"


def load_models():
    actor = VisionDriverNet()
    critic = CriticNet()

    if os.path.exists(RL_BRAIN_FILE):
        actor.load_state_dict(torch.load(RL_BRAIN_FILE, map_location="cpu", weights_only=True), strict=False)
        print(f"Loaded RL actor from {RL_BRAIN_FILE}")
    elif os.path.exists(BRAIN_FILE):
        actor.load_state_dict(torch.load(BRAIN_FILE, map_location="cpu", weights_only=True), strict=False)
        print(f"Warm-started RL actor from {BRAIN_FILE}")
    else:
        print("Starting fresh RL actor")

    if os.path.exists(CRITIC_FILE):
        critic.load_state_dict(torch.load(CRITIC_FILE, map_location="cpu", weights_only=True))

    actor.eval()
    critic.eval()
    use_anchor = os.path.exists(BRAIN_FILE) or os.path.exists(RL_BRAIN_FILE)
    return actor, critic, use_anchor


def main():
    live_actor, live_critic, use_anchor = load_models()
    trainer = AsyncPPOTrainer(live_actor, live_critic, use_anchor)
    vision = TrackVision()

    held_keys = set()
    rollout = []
    motion_hist = deque(maxlen=12)
    action_trail = deque(maxlen=6)
    err_history = deque(maxlen=12)
    self_action_trace = np.zeros(5, dtype=np.float32)

    state = {"scheme": "ARROWS", "steer_gain": 0.90, "v_bias": 0, "auto_cal": False, "lite_hud": False}
    wide_streak = 0
    cal_cooldown = 0
    recenter_ticks = 0
    recenter_dir = 0.0

    prev_full_gray = None
    frozen_frames = 0
    stuck_frames = 0
    wall_scrape_frames = 0
    impact_cooldown = 0
    close_rival_tracker = 0
    overtakes = 0
    lesson_msg = ""
    lesson_timer = 0
    fps_est = 18.0
    last_t = time.perf_counter()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=BROWSER_ARGS)
        context = browser.new_context(no_viewport=True)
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
            "3. Press Enter to start.\n"
            "   Keys: K arrows/WASD | [ ] gain | - = mask | C auto-cal | H lite HUD | 1-6 save | Q quit\n"
        )
        page.bring_to_front()

        try:
            while True:
                now = time.perf_counter()
                fps_est = 0.85 * fps_est + 0.15 * (1.0 / max(1e-3, now - last_t))
                last_t = now

                keys = KEY_SCHEMES[state["scheme"]]
                updates, last_avg_r, banner = trainer.sync_into(live_actor, live_critic)
                if banner:
                    lesson_msg, lesson_timer = banner, 24

                res = cdp.send(
                    "Page.captureScreenshot",
                    {"format": "jpeg", "quality": 45, "optimizeForSpeed": True},
                )
                frame = cv2.imdecode(np.frombuffer(base64.b64decode(res["data"]), np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                if frame.shape[1] != VIEW_W or frame.shape[0] != VIEW_H:
                    frame = cv2.resize(frame, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)

                obs, hud = vision.analyze(frame, v_bias=state["v_bias"])
                wall_prox = vision.wall_proximity
                pred_curv, pred_steer, pred_wall_risk = vision.pred_curv, vision.pred_steer, vision.pred_wall_risk
                lane_pos, lane_vel = vision.lane_pos, vision.lane_vel
                rival_info = vision.rival_info
                ai_rgb = crop_ai_view(frame)
                vec = np.concatenate([obs, self_action_trace]).astype(np.float32)

                full_gray = cv2.cvtColor(cv2.resize(frame, (160, 100)), cv2.COLOR_BGR2GRAY)
                full_diff = float(np.mean(cv2.absdiff(full_gray, prev_full_gray))) if prev_full_gray is not None else 5.0
                prev_full_gray = full_gray
                frozen_frames = frozen_frames + 1 if full_diff < 1.2 else 0

                with torch.no_grad():
                    img_t = imgs_to_tensor([ai_rgb])
                    vec_t = torch.from_numpy(vec).unsqueeze(0)
                    logits, _ = live_actor.forward_with_wall(img_t, vec_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    action_t = dist.sample()
                    action = int(action_t.item())
                    log_prob = float(dist.log_prob(action_t).item())
                    probs = dist.probs[0].numpy()
                    val = float(live_critic(img_t, vec_t).item())

                if frozen_frames >= 18:
                    set_keys(set())
                    rollout.clear()
                    stuck_frames = wall_scrape_frames = close_rival_tracker = recenter_ticks = 0
                    recenter_dir = 0.0
                    err_history.clear()
                    draw_ai_mind_hud(
                        hud, ai_rgb, probs, action, action_trail, (255, 200, 60),
                        "STATIC SCREEN - PAUSED",
                        f"STANDBY | {state['scheme']} Gain:{state['steer_gain']:.2f} Mask:{state['v_bias']:+d}",
                    )
                    cv2.imshow("Speedway RL", hud)
                    keep_running, _ = handle_hotkey(cv2.waitKey(1) & 0xFF, state, live_actor, set_keys)
                    if not keep_running:
                        break
                    continue

                lw, fw, rw = wall_prox
                _, rival_close, rival_seen, motion = obs[5:]
                gain = state["steer_gain"]

                if recenter_ticks > 0 and (
                    abs(lane_pos) <= 0.15
                    or (recenter_dir > 0 and lane_pos >= -0.15)
                    or (recenter_dir < 0 and lane_pos <= 0.15)
                ):
                    recenter_ticks = 0
                    recenter_dir = 0.0
                    lesson_msg, lesson_timer = "Centered", 14

                recentering = recenter_ticks > 0
                if recentering:
                    recenter_ticks -= 1
                    wide_streak = 0
                    raw_pull = gain * (1.05 * (-lane_pos) - 0.65 * lane_vel)
                    if recenter_dir > 0:
                        cmd_u = float(np.clip(max(0.18, raw_pull), 0.0, 0.72))
                    else:
                        cmd_u = float(np.clip(min(-0.18, raw_pull), -0.72, 0.0))
                else:
                    center_pull = 0.85 * (-lane_pos) - 0.75 * lane_vel
                    rl_residual = -0.06 if action == 1 else (0.06 if action == 2 else 0.0)
                    raw_err = float(np.clip(0.55 * center_pull + 0.55 * pred_steer, -1.10, 1.10))
                    cmd_u = gain * raw_err + (rl_residual if abs(lane_pos) < 0.35 and pred_wall_risk < 0.20 else 0.0)

                    # Prevent steering further outward once close to either road edge
                    if lane_pos < -0.52:
                        cmd_u = max(cmd_u, 0.38 * gain) if lane_vel <= 0.03 else max(cmd_u, 0.0)
                    elif lane_pos > 0.52:
                        cmd_u = min(cmd_u, -0.38 * gain) if lane_vel >= -0.03 else min(cmd_u, 0.0)

                    err_history.append(raw_err)
                    if cal_cooldown > 0:
                        cal_cooldown -= 1
                    if state["auto_cal"] and motion > 0.15 and cal_cooldown == 0 and len(err_history) >= 10:
                        recent = list(err_history)
                        signs = [int(np.sign(e)) for e in recent if abs(e) > 0.14]
                        flips = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])
                        if abs(raw_err) > 0.35 and np.sign(recent[-1]) == np.sign(recent[-2]):
                            wide_streak += 1
                        else:
                            wide_streak = max(0, wide_streak - 1)
                        if flips >= 4:
                            state["steer_gain"] = max(0.45, round(gain - 0.05, 2))
                            cal_cooldown = 18
                        elif wide_streak >= 6:
                            state["steer_gain"] = min(1.50, round(gain + 0.05, 2))
                            wide_streak = 0
                            cal_cooldown = 16

                overtake_flag = None if recentering else compute_overtake_assist(obs, wall_prox, pred_curv, rival_info)
                stage, executed_action, maneuver_tag = apply_steering(
                    page, set_keys, keys, cmd_u, obs, motion, lane_pos,
                    pred_curv, pred_steer, pred_wall_risk, overtake_flag,
                    recentering, updates, last_avg_r,
                )

                self_action_trace *= 0.65
                self_action_trace[executed_action] += 0.35
                action_trail.append(SHORT_ACTIONS[executed_action])

                min_front = float(min(obs[1], obs[2], obs[3]))
                avg_motion = float(np.mean(motion_hist)) if len(motion_hist) >= 6 else motion
                on_side_wall = abs(lane_pos) > 0.82 or (abs(lw - rw) > 0.38 and max(lw, rw) > 0.85)

                stuck_frames = stuck_frames + 1 if motion < 0.13 else max(0, stuck_frames - 1)
                wall_scrape_frames = wall_scrape_frames + 1 if (min_front < 0.14 or on_side_wall) else max(0, wall_scrape_frames - 1)
                sudden_impact = (
                    len(motion_hist) >= 6
                    and avg_motion > 0.24
                    and motion < avg_motion * 0.45
                    and (min_front < 0.34 or abs(lane_pos) > 0.72 or (rival_seen > 0.5 and rival_close > 0.42))
                )
                motion_hist.append(motion)
                if impact_cooldown > 0:
                    impact_cooldown -= 1

                crash_reason = None
                if impact_cooldown == 0:
                    if stuck_frames >= 7:
                        crash_reason = "STUCK"
                    elif wall_scrape_frames >= 3:
                        crash_reason = "WALL"
                    elif sudden_impact:
                        crash_reason = "IMPACT"

                passed_rival = False
                if rival_seen > 0.5 and rival_close > 0.38 and rival_info["state"] != "PASSING_US":
                    close_rival_tracker = min(close_rival_tracker + 1, 20)
                elif close_rival_tracker >= 3 and (rival_seen < 0.5 or rival_close < 0.18):
                    if crash_reason is None and motion > 0.18:
                        passed_rival = True
                        overtakes += 1
                        lesson_msg, lesson_timer = f"Overtake #{overtakes}", 20
                    close_rival_tracker = 0
                elif crash_reason is not None:
                    close_rival_tracker = 0

                reward = compute_rl_reward(
                    obs, pred_steer, pred_wall_risk, lane_pos, rival_info, action, crash_reason, passed_rival
                )
                done = crash_reason is not None
                rollout.append((ai_rgb.copy(), vec.copy(), action, log_prob, reward, done, val, (float(lw), float(fw), float(rw))))

                if recentering:
                    status_color = (0, 235, 255)
                elif abs(lane_pos) < 0.35:
                    status_color = (70, 255, 110)
                elif abs(lane_pos) < 0.55:
                    status_color = (0, 210, 255)
                else:
                    status_color = (60, 120, 255)

                if done:
                    impact_cooldown = 14
                    wide_streak = 0
                    trainer.enqueue(list(rollout), 0.0, True, crash_reason)
                    rollout.clear()
                    status_color = (60, 70, 255)

                    on_wall = abs(lane_pos) > 0.38 or abs(lw - rw) > 0.25
                    if on_wall or crash_reason == "STUCK":
                        left_open = float(obs[0] + obs[1])
                        right_open = float(obs[3] + obs[4])
                        hit_left = ((-lane_pos) + (lw - rw) + 0.50 * (right_open - left_open)) > 0.0
                        recenter_dir = 1.0 if hit_left else -1.0
                        recenter_ticks = 10
                        esc_key = keys["right"] if hit_left else keys["left"]
                        lesson_msg = f"{crash_reason}: recovering {'right' if hit_left else 'left'}"
                        lesson_timer = 20

                        if crash_reason == "STUCK":
                            set_keys({keys["down"]})
                            page.wait_for_timeout(240)
                            set_keys({keys["up"], esc_key})
                            page.wait_for_timeout(110)
                            set_keys({keys["up"]})
                            stuck_frames = 0
                            motion_hist.clear()
                            vision.prev_gray = None
                        else:
                            set_keys({esc_key})
                            page.wait_for_timeout(40)
                            set_keys({keys["up"], esc_key})
                            page.wait_for_timeout(90)
                            set_keys({keys["up"]})
                            wall_scrape_frames = 0
                    else:
                        set_keys({keys["up"]})
                        wall_scrape_frames = 0
                elif len(rollout) >= ROLLOUT_LEN:
                    trainer.enqueue(list(rollout), val, False)
                    rollout.clear()

                if lesson_timer > 0:
                    lesson_timer -= 1
                else:
                    lesson_msg = ""

                extra = maneuver_tag or ("+NITRO" if keys["nitro"] in held_keys else "")
                bottom_text = (
                    f"RL | {ACTION_NAMES[executed_action]}{extra} | "
                    f"Gain:{state['steer_gain']:.2f} Mask:{state['v_bias']:+d} | {fps_est:.0f}FPS"
                )
                if not state["lite_hud"]:
                    draw_ai_mind_hud(hud, ai_rgb, probs, executed_action, action_trail, status_color, lesson_msg, bottom_text)
                    draw_steering_gauge(hud, cmd_u, stage, held_keys, state["scheme"], state["auto_cal"], recentering)
                    cv2.imshow("Speedway RL", hud)
                elif vision.frame_idx % 12 == 0:
                    mini = np.zeros((56, 540, 3), dtype=np.uint8)
                    cv2.putText(
                        mini, f"LITE [H=full] | {bottom_text}",
                        (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 235, 130), 1, cv2.LINE_AA,
                    )
                    cv2.imshow("Speedway RL", mini)

                keep_running, msg = handle_hotkey(cv2.waitKey(1) & 0xFF, state, live_actor, set_keys)
                if msg:
                    lesson_msg, lesson_timer = msg, 18
                if not keep_running:
                    break
        except (KeyboardInterrupt, PlaywrightError):
            pass
        except Exception:
            traceback.print_exc()
        finally:
            total_updates = trainer.stop_and_save()
            vision.close()
            try:
                set_keys(set())
            except Exception:
                pass
            cv2.destroyAllWindows()
            try:
                browser.close()
            except Exception:
                pass
            print(f"\nSaved {RL_BRAIN_FILE} | gain {state['steer_gain']:.2f} | updates {total_updates}")


if __name__ == "__main__":
    main()
