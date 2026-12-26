import base64
import os

import cv2
import numpy as np
from playwright.sync_api import Error as PlaywrightError, sync_playwright

from vision import TrackVision, VIEW_H, VIEW_W

GAME_URL = "https://poki.com/en/g/speedway-racing"
DATA_FILE = "my_driving_data.npz"
ACTION_NAMES = ["GAS", "GAS+LEFT", "GAS+RIGHT", "BRAKE", "COAST"]

KEY_CAPTURE_JS = """
(() => {
  const track = (down) => (e) => {
    if (down && e.repeat) return;
    if (window.pyReportKey) window.pyReportKey(e.key.toLowerCase(), down);
  };
  window.addEventListener('keydown', track(true), true);
  window.addEventListener('keyup', track(false), true);
  window.addEventListener('blur', () => {
    if (window.pyClearKeys) window.pyClearKeys();
  });
})();
"""


def keys_to_action(held):
    up = "w" in held or "arrowup" in held
    left = "a" in held or "arrowleft" in held
    right = "d" in held or "arrowright" in held
    down = "s" in held or "arrowdown" in held

    if down:
        return 3
    if left and not right:
        return 1
    if right and not left:
        return 2
    if up:
        return 0
    return 4


def capture_session():
    held_keys = set()
    samples = []

    def on_key(key_name, is_down):
        if is_down:
            held_keys.add(key_name)
        else:
            held_keys.discard(key_name)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        context.expose_function("pyReportKey", on_key)
        context.expose_function("pyClearKeys", held_keys.clear)
        context.add_init_script(KEY_CAPTURE_JS)

        page = context.new_page()
        cdp = context.new_cdp_session(page)
        page.goto(GAME_URL)

        input(
            "\n1. Start a race in the browser.\n"
            "2. Press Enter here to begin recording.\n"
            "3. Click inside the game canvas and drive normally.\n"
            "4. Close Chromium or press Ctrl+C when done.\n"
        )
        page.bring_to_front()

        try:
            while True:
                page.wait_for_timeout(90)
                res = cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 65})
                raw = base64.b64decode(res["data"])
                action = keys_to_action(held_keys)
                samples.append((raw, action))
                print(
                    f"\rRecorded: {len(samples):4d} | Action: {ACTION_NAMES[action]:10s}",
                    end="",
                    flush=True,
                )
        except (KeyboardInterrupt, PlaywrightError):
            pass
        finally:
            try:
                browser.close()
            except PlaywrightError:
                pass

    print()
    return samples


def extract_observations(samples):
    vision = TrackVision()
    obs_list, actions = [], []

    try:
        for idx, (raw, action) in enumerate(samples, 1):
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            obs, _ = vision.analyze(frame)
            # Skip stationary idle frames (likely menus or countdowns)
            if action == 4 and obs[8] < 0.05:
                continue
            obs_list.append(obs)
            actions.append(action)
            if idx % 50 == 0 or idx == len(samples):
                print(f"\rProcessed: {idx}/{len(samples)}", end="", flush=True)
    finally:
        vision.close()

    print()
    return obs_list, actions


def main():
    samples = capture_session()
    if not samples:
        print("No frames recorded.")
        return

    print(f"Extracting features from {len(samples)} frames...")
    obs_list, actions = extract_observations(samples)
    if not obs_list:
        print("No active driving frames found. Make sure the game canvas had focus.")
        return

    X = np.array(obs_list, dtype=np.float32)
    y = np.array(actions, dtype=np.int64)

    if os.path.exists(DATA_FILE):
        old = np.load(DATA_FILE)
        X = np.concatenate([old["X"], X], axis=0)
        y = np.concatenate([old["y"], y], axis=0)

    np.savez(DATA_FILE, X=X, y=y)
    print(f"Saved {len(X)} frames to {DATA_FILE}")


if __name__ == "__main__":
    main()
