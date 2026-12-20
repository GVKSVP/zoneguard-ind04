# 🦺 ZoneGuard

**Hackday 2.0 · Problem IND04: Edge-Computed Computer Vision for Real-Time PPE Compliance**

ZoneGuard watches factory cameras and tells a supervisor who needs help right now: a missing helmet or vest, a person in a robot cell while the robot runs, a person very close to a forklift, or somebody about to walk into that robot cell. It also says when a camera cannot see.

> Prototype. It helps a supervisor and does not replace safety equipment, machine guards or trained staff.

![Control room](docs/screenshots/control_room.png)

## What makes it different

- **It warns before the danger.** If a person walks towards a running robot and would reach its zone within two seconds, a warning comes first.
- **Live gate.** Stand in front of a webcam, and the real model says if helmet and vest are on.
- **A shift report that says what to fix first**, ready to print. It shows places, not people.
- **Quiet until something is wrong.** The screen is dark, and one big camera shows the most urgent place. The strong colours are those of real safety signs: red for stop, yellow for a warning, green for safe. There is always a sign or a word too, so nobody depends on colour alone.
- **Each zone has its own rules.** Draw a zone, choose the gear. A robot zone is closed only while the robot runs.
- **The gear must be on the right person.** A helmet in the hand does not count.
- **Three answers, not two:** wearing, missing, or *can't tell*. "Can't tell" goes to a human.
- **Spoken alerts** in English, Hindi and Telugu, without internet.
- **Each person is counted once**, also in your own video with a moving camera, and when somebody is hidden for a moment.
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
| `tracker.py` | Keeps the same number for a person, also when the camera moves or the person is hidden for up to 2.5 seconds |
| `video.py` | Looks back over an uploaded video: counts each person once and gives one steady answer |
| `monitor.py` | Joins the parts, checks the camera view, draws, blurs faces |
| `screens/` | The video wall and the live gate in the browser. They only show results; Python makes every safety decision |
| `report.py` | The shift report: what to fix first |
| `edge.py` | Simulates many cameras on one small computer |
| `prepare_data.py`, `train.py` | Prepare the photos and train |
| `evaluate.py`, `benchmark.py` | Measure errors and speed, and save them in `results/` |
| `make_clips.py`, `make_slides.py` | Make the synthetic clips and the slides |
| `test_rules.py` | Tests with exact positions and known answers |

A longer explanation is in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Results

Measured once on **100 photos that the model never saw** in training. All numbers come from files in `results/`.

| | Without a helmet | Without a vest |
|---|---|---|
| **Caught** | **48 of 61** | **41 of 49** |
| Missed | 13 | 8 |
| – called "wearing" | 3 | 2 |
| – "can't tell", sent to a human | 7 | 3 |
| – person not found | 3 | 3 |
| False alarms | 7 | 6 |

| Harder situations (test photos) | No helmet: caught | No vest: caught | False alarms |
|---|---|---|---|
| crowded (5 or more people) | 13 of 23 | 6 of 10 | 6 |
| far away (under 15% of picture height) | 9 of 20 | 8 of 14 | 6 |
| dark photo | 6 of 6 | 1 of 2 | 0 |
| partly hidden by another person | 2 of 2 | 2 of 2 | 4 |
| all photos made dark (25% light) | 44 of 61 | 38 of 49 | 17 |
| all photos blurred | 34 of 61 | 32 of 49 | 22 |

The last two rows use the same photos, made dark or blurred by us.

| The model looks for | Precision | Recall | mAP50 | Examples |
|---|---|---|---|---|
| person | 99.5% | 93.4% | 97.5% | 228 |
| helmet | 97.1% | 88.2% | 93.6% | 152 |
| vest | 98.7% | 88.7% | 95.0% | 168 |
| no helmet | 75.4% | 70.3% | 75.2% | 74 |
| no vest | 69.4% | 86.2% | 81.7% | 58 |
| forklift | 100.0% | 82.1% | 88.6% | 28 |

Mean mAP50: 88.6%.

**Video alerts:** 7 of 7 planned events in four synthetic clips raised an alert, with 0 repeated and 0 false alerts. This checks the alert logic and is too small to prove accuracy.

**Speed** (one picture, all steps; laptop, not a small edge device):

| Hardware | Typical (median) | Slow case (95th percentile) |
|---|---|---|
| Intel(R) Core(TM) i7-14650HX | 130 ms | 158 ms |
| NVIDIA GeForce RTX 5060 Laptop GPU | 35 ms | 53 ms |

**Why this model?** We compared four on the validation photos and chose the one that missed the fewest people. Training with bigger pictures (1280 pixels) did not help, so we kept 960:

| Model | No helmet: caught | No vest: caught | False alarms |
|---|---|---|---|
| Nano, 640 pixels | 116 of 160 | 80 of 112 | 17 |
| Small, 640 pixels | 128 of 160 | 91 of 112 | 25 |
| **Small, 960 pixels (used)** | 137 of 160 | 99 of 112 | 22 |
| Small, 1280 pixels | 138 of 160 | 97 of 112 | 22 |

The ONNX file gave the same 620 of 620 boxes as the original model on 50 photos.

## Limits

- The model learned from 700 photos, some of them computer-made. It must be tested on photos from the real site before use.
- Small, far-away people and bare heads are the hardest.
- The video clips are synthetic, and we adjusted their pictures while making them, until the model saw the people clearly. An early version of the new clips gave one false alert. They test the alert logic, not accuracy in a real factory.
- Some labels in the photo set can be argued about, for example grey caps or work jackets with thin reflective strips. We did not change the test labels.
- The halls in the clips and sample photos come from validation and test photos, with the original people removed. The people in them were never used for training.
- Zones and distances are judged from a flat picture, not measured in metres.
- The robot signal is a switch in the app. No real robot or small edge device was used.
- The control room shows pre-recorded detections with live rules. "Gate check" and "Photo check" run the model live.
- The early warning assumes that people keep walking in a straight line. It was tested on one synthetic event and not on real walking.
- In your own videos, only the first 10 seconds are checked. A person who is hidden for more than 2.5 seconds can get a new number, and the model can still be wrong about small or far-away people.
- The live gate was tested with a simulated webcam. It does not open a real gate.

## Repeat our numbers

Install PyTorch and `requirements-train.txt`, download the dataset from the link in [docs/SOURCES.md](docs/SOURCES.md) into `data/raw/cppe/`, then run:

```
python prepare_data.py
python train.py --name ppe_s
python train.py --name ppe_n --model yolo26n.pt
python train.py --name ppe_s960 --size 960 --batch 8
python train.py --name ppe_s1280 --size 1280 --batch 4
python train.py --name ppe_s960 --size 960 --export     (the same for the others, with their own name and size)
python evaluate.py compare                              (then copy the best one to models/ppe.onnx)
python make_clips.py
python evaluate.py thresholds
python evaluate.py clips
python evaluate.py test
python benchmark.py                                     (and --gpu)
pytest
```

## Credits and licence

- Photos: Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cut out people and placed them in new scenes.
- Model: fine-tuned from Ultralytics YOLO26, AGPL-3.0. For this reason this project is also published under [AGPL-3.0](LICENSE).
- Typeface: Barlow, by The Barlow Project Authors, [SIL Open Font License 1.1](static/fonts/OFL.txt). The signs and the logo were drawn for this project.
- Voices: see [static/sounds/README.md](static/sounds/README.md). All sources: [docs/SOURCES.md](docs/SOURCES.md).
