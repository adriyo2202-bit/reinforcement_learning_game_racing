# Speedway Racing AI

Plays [Speedway Racing on Poki](https://poki.com/en/g/speedway-racing) in Chromium using OpenCV road tracking, YOLO rival detection, and PyTorch models.

## Clone and Execute

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python3 -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

`vision.py` looks for a local `yolo*.pt` file in the project folder and falls back to `yolov8n.pt` if none is present.

Run any of the scripts from the project folder:

```bash
python record_me.py        # record manual laps -> my_driving_data.npz
python learn_from_me.py    # train DriverNet -> my_driver_brain.pt
python ai_drive.py         # live CNN + vector policy with online updates
python ai_drive.py --race  # inference only using my_vision_brain_best.pt
python ai_rl.py            # async PPO training loop
```

Start a race in the Chromium window that opens, click inside the game canvas so it has keyboard focus, then press Enter in the terminal.

## Scripts

- `vision.py` — segments the asphalt mask, tracks the dashed centerline, casts 5 distance rays, fits a short-horizon steering arc, and runs YOLO on a background thread for rival cars.
- `record_me.py` — captures gameplay frames and keyboard input into `my_driving_data.npz` while you drive manually.
- `learn_from_me.py` — trains a small MLP (`DriverNet`) on `my_driving_data.npz` and writes `my_driver_brain.pt`.
- `ai_drive.py` — runs a CNN + vector policy (`VisionDriverNet`) with online dagger-style updates and an OpenCV HUD. Pass `--race` to lock weights and load `my_vision_brain_best.pt`.
- `ai_rl.py` — runs an async PPO loop on top of `VisionDriverNet` plus a center-seeking controller and recovery logic.

## HUD hotkeys

`ai_drive.py`:
- `W` / `A` / `S` / `D` — push a manual correction on recent frames
- `1`–`6` — save a checkpoint as `vision_brain_rank_<n>.pt` and `my_vision_brain_best.pt`
- `Q` — quit

`ai_rl.py`:
- `K` — toggle arrow keys / WASD
- `[` / `]` — decrease / increase steering gain
- `-` / `=` — tighten / widen asphalt threshold
- `C` — toggle auto-calibration
- `H` — toggle lite HUD
- `1`–`6` — save a checkpoint as `rl_brain_rank_<n>.pt` and `my_vision_brain_best.pt`
- `Q` — quit
