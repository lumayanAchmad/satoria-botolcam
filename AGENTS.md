# AGENTS.md

Satoria Bottle Vision & IoT: two bottle counters publish MQTT → `bridge` normalizes and persists them → `dashboard` polls the bridge HTTP API. Counter 2 is the YOLOv8n edge-AI pipeline in `vision/benchmark_ai`. Docs, code comments, and UI copy are Indonesian; keep new prose in Indonesian.

## No root workspace

`bridge/` and `dashboard/` are independent npm packages; `vision/` is Python. There is no root manifest, task runner, or CI — run each component from its own directory and don't look for root-level tests.

## Commands

```bash
# Infrastructure: Mosquitto 1883/9001 + Postgres 5432
cd docker && docker compose up -d

# Bridge API on :3001 — requires bridge/.env (copy .env.example; file is gitignored)
cd bridge && npm install && npm start

# Dashboard on :5173
cd dashboard && npm install && npm run dev
cd dashboard && npm run build          # the only meaningful frontend check

# Counter 2 (Windows, Python 3.11.8 in venv_ai)
venv_ai\Scripts\activate
pip install -r vision/benchmark_ai/requirements.txt
cd vision/benchmark_ai
python live_ryzen_onnx.py --video "../../vision/botol1menit360.mp4"   # ONNX FP32 default
python live_intel.py --no-mqtt                                         # OpenVINO FP16
python -m unittest test_counting_logic -v                              # 4 fast tests
```

- `vision/requirements.txt` is empty; the real dependency list is `vision/benchmark_ai/requirements.txt`.
- `cd dashboard && npm run lint` currently fails: ESLint 9 is installed but no `eslint.config.js` is committed.
- The bridge has no tests; `node --check bridge.js` only catches syntax errors.

## MQTT contract

- Counters publish JSON to `vision/<device>/count`; the bridge subscribes to `vision/+/count`. Adding a counter means publishing to a new topic with that shape — no bridge change needed.
- Required: numeric `total_count` (legacy `total_passed` accepted). Optional: `device_id`/`counter_id`, `timestamp` (epoch seconds/ms or ISO-8601), `session_id`, `fps`. Messages without a numeric count are dropped.
- Payloads are **cumulative totals, not deltas**. The bridge stores every message; the dashboard headline total is `total_count` of the most recent log entry, so with both counters running it reflects whichever device reported last.
- `docker/init.sql` must stay in sync with the columns inserted by `bridge/bridge.js` (`production_logs`).
- `dashboard/src/App.jsx` hardcodes `http://localhost:3001/api/logs` and a 5 s poll; changing the bridge port means editing that file (no env var).

## Vision pipeline gotchas

- Screen capture in `live_*.py` uses Windows-only APIs (`ctypes.windll`, `mss`). Use `--video` for file input; camera/live mode also assumes a visible `scrcpy` window titled `BotolCam`.
- Frames are resized to 640×360 (`PROC_WIDTH`/`PROC_HEIGHT`) before inference. `--line-x` (default 480), ROI (`ROI_MAX_CENTROID_Y=255`), and box-size filters are in that 640×360 space, not in the camera or file resolution.
- There are near-duplicate runtimes. The supported ones are `live_ryzen_onnx.py`, `live_intel.py`, and `live_scrcpy.py`; `live_ryzen.py` and `live_ryzen_original.py` are older variants, so don't edit them expecting changes to propagate.
- `counting_logic.py` is the only unit-tested module, but the `live_*.py` runtimes inline their own crossing/handoff logic and do not import it. Green tests do not validate runtime counting.
- `live_intel.py` needs `best_openvino_model/` (FP16), created with `yolo export model=best.pt format=openvino imgsz=640 half=True`. `live_ryzen_onnx.py --backend openvino` needs `best_int8_openvino_model/`. Neither OpenVINO folder is committed.
- Only `vision/benchmark_ai/best.pt` and `best.onnx` are tracked. `.gitignore` blocks `*.pt`, `*.onnx`, `*.bin`, `*.xml`, `*_openvino_model/`, `*.mp4`, and `*.zip`, so committing a new model requires editing `.gitignore`.
- Generated artifacts are ignored: `outputs/`, `runs/`, `bridge/data_log.json*`, `dashboard/dist/`, `session-*.md`. Never hand-edit or commit them.
- Root `count_openvino_v2.py` is a separate standalone OpenVINO counter with its own CLI and optional MQTT; it is not wired into `bridge`/`dashboard`. Don't confuse it with the `live_*.py` runtimes.

## Where to read more

- `README.md` — topology, folder map, full run instructions.
- `vision/benchmark_ai/TUNING_NOTES.md` — ROI, handoff, anti-ID-stealing, backend choice.
- `vision/benchmark_ai/BENCHMARK_LOG.md` — FPS/accuracy results per device.
- `vision/benchmark_ai/README_DEPLOY.md` — deploy package and runtime dependencies.

## Agent skills

### Issue tracker

Issues live as GitHub issues in `lumayanAchmad/satoria-botolcam-edge-ai`, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Triage uses the five canonical labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Skills
All agent skills are located in the `.agents/skills/` directory. 
Load all SKILL.md files from this directory as available slash commands.
