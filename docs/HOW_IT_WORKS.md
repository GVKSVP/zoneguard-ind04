# How ZoneGuard works, in plain English

Think of a new guard who watches a camera. The guard does six things, and so does the program.

1. **Look** (`detector.py`). A trained model looks at one picture and draws boxes around people, helmets, bare heads, vests, bodies without a vest, and forklifts. Each box has a score for how sure it is.
2. **Match** (`rules.py`, `judge_gear`). Which helmet belongs to whom? A helmet counts only if its box is in the top part of that person. A helmet in the hand is too low, so it does not count. If the model sees no helmet *and* no bare head, the answer is "can't tell".
3. **Place** (`rules.py`, `zone_of`). We take the point between the feet and check which zone on the floor it is in. We do not use the middle of the body, because a person can lean over a line without stepping over it.
4. **Apply the rules** (`rules.py`, `check_scene`). Each zone has a list of required gear. A robot zone is closed while the robot runs.
5. **Look ahead** (`rules.py`, `heading_into`). We compare where the feet were one second ago with where they are now, and continue that line for two seconds. If it reaches the zone of a running robot, the person gets an early warning.
6. **Alert calmly** (`tracker.py` and `rules.py`, `AlertLog`). The tracker gives each person a number. It compares boxes and heads between frames, takes out the movement of the camera, and allows a hidden person to walk on for up to 2.5 seconds. A problem must be seen in about 60% of the frames of one second. Then one alert starts. It ends after one second without the problem.

**Your own video** (`video.py`) is checked about 6 times per second, up to 10 seconds. Then the program looks back over the whole video. Everybody who was in view for at least 0.7 seconds and is at least 40 pixels tall gets one number. "Missing" is only said when there was a steady alert.

**The shift report** (`report.py`) adds up the unsafe seconds for each zone. It puts the most serious problem first and gives one fixed piece of advice for each kind of problem. No AI writes this text.

**Why two parts, AI and plain rules?** The AI only answers "what is in the picture?". The safety decision is normal code that anybody can read, test and change. We do not need to train again when a rule changes.

**Words you may hear**

| Word | Meaning |
|---|---|
| Training, validation, test | Photos to learn from, photos to choose settings with, and photos for one final exam |
| Precision | When it says "no helmet", how often is that right? |
| Recall | Of all people without a helmet, how many did it find? |
| mAP50 | One score from 0 to 1 that combines both, for boxes that overlap the true box by at least half |
| Threshold | The lowest score we accept. We chose it on validation photos only. |
| ONNX | A standard file format for models. It runs without the big training software. |
| Edge | A computer near the camera, inside the factory, instead of a far-away cloud |
| Latency | How long one picture takes |
