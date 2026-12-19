# 🦺 ZoneGuard

**Hackday 2.0 · Problem IND04: Edge-Computed Computer Vision for Real-Time PPE Compliance**

ZoneGuard watches factory cameras and tells a supervisor who needs help right now: a missing helmet or vest, a person in a robot cell while the robot runs, a person very close to a forklift, or a camera that cannot see.

> Prototype. It helps a supervisor and does not replace safety equipment, machine guards or trained staff.

![Control room](docs/screenshots/control_room.png)

## What makes it different

- **Each zone has its own rules.** Draw a zone, choose the gear. A robot zone is closed only while the robot runs.
- **The gear must be on the right person.** A helmet in the hand does not count.
- **Three answers, not two:** wearing, missing, or *can't tell*. "Can't tell" goes to a human.
- **One steady alert per event**, with a start, an end and a severity. Single wrong frames change nothing.
- **A blind camera raises an alert**, because it must not look like a safe camera.
- **Honest results.** The app shows what it missed and its false alarms.
- **Private by design.** Detection runs on the computer that runs the app. Faces are blurred. No face recognition, names or worker scores.

## Run it

Python 3.13:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

No key, internet connection or graphics card is needed after the installation.

## How it works

`camera picture → find people and gear (ONNX model) → link gear to the right person → zone under the feet → rules of that zone → steady alert`

| File | Job |
|---|---|
| `app.py` | Screens |
| `detector.py` | Runs the ONNX model |
| `rules.py` | Linking gear, zones, rules, alerts. Plain code, no AI |
| `tracker.py` | Keeps the same number for a person between frames |
| `monitor.py` | Joins the parts, checks the camera view, draws, blurs faces |
| `edge.py` | Simulates many cameras on one small computer |
| `prepare_data.py`, `train.py` | Prepare the photos and train |
| `evaluate.py`, `benchmark.py` | Measure errors and speed, and save them in `results/` |
| `make_clips.py`, `make_slides.py` | Make the synthetic clips and the slides |
| `test_rules.py` | Tests with exact positions and known answers |

A longer explanation is in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

<!-- RESULTS -->

## Limits

- The model learned from 700 photos, some of them computer-made. It must be tested on photos from the real site before use.
- Small, far-away people and bare heads are the hardest.
- The video clips are synthetic. They test the alert logic, not accuracy in a real factory.
- Zones and distances are judged from a flat picture, not measured in metres.
- The robot signal is a switch in the app. No real robot or small edge device was used.
- The control room shows pre-recorded detections with live rules. "Check a photo" runs the model live.

## Repeat our numbers

Install PyTorch and `requirements-train.txt`, download the dataset from the link in [docs/SOURCES.md](docs/SOURCES.md) into `data/raw/cppe/`, then run:

```
python prepare_data.py
python train.py
python train.py --export
python make_clips.py
python evaluate.py thresholds
python evaluate.py clips
python evaluate.py test
python benchmark.py
pytest
```

## Credits and licence

- Photos: Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cut out people and placed them in new scenes.
- Model: fine-tuned from Ultralytics YOLO26, AGPL-3.0. For this reason this project is also published under [AGPL-3.0](LICENSE).
- Voices: see [sounds/README.md](sounds/README.md). All sources: [docs/SOURCES.md](docs/SOURCES.md).
