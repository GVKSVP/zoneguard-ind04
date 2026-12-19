# Demo script (3 minutes)

**Before you start:** open the online app 5 minutes early, because a free server sleeps when nobody uses it. Keep the local app open in a second tab (`streamlit run app.py`). Turn the sound on. Close other programs.

| Time | Click | Say |
|---|---|---|
| 0:00 | Control room is open. Do not click yet. | "One guard cannot watch many cameras. A person without a helmet, or inside a robot cell, is easy to miss. ZoneGuard shows the most serious camera first." |
| 0:20 | **Play the cameras** | "These are four simulated cameras. Here a worker walks into the robot cell wearing all the gear, so a simple helmet detector would say everything is fine. We raise our highest alert." |
| 0:45 | **Pause** when the robot alert is visible. Turn **Robot is running** off. | "Now the robot is stopped. The same person in the same place is allowed. The rule depends on the zone and on the machine." Turn it on again. |
| 1:05 | Point at Camera 4 | "This camera is covered. A blind camera must not look like a safe camera, so it raises its own alert." |
| 1:15 | **Spoken alert: తెలుగు** or **हिन्दी** | "Alerts are also spoken in the worker's language. The sound files are stored, so no internet is needed." |
| 1:25 | **Check a photo**, sample **Helmet in the hand** | "This runs the real model now. This worker has a helmet, but in the hand. We say: missing." |
| 1:45 | Sample **Head hidden behind a board** | "Here nobody can see the head. We do not guess. We say: can't tell, a person should check." |
| 2:00 | **Zones and rules**, switch on **vest** for a zone | "A supervisor can change the rules or draw a new zone without programming." |
| 2:15 | **Honest results** | "This is our test on photos the model never saw. We show what we missed and our false alarms, not only the good numbers." Read the two "Caught" and "Missed" numbers. |
| 2:35 | **Edge simulation**, move **Cameras** up until it is overloaded | "All pictures are checked locally. Only short text alerts need to leave. If the computer is overloaded, old pictures are skipped, so alerts stay up to date. This is a simulation on a laptop." |
| 2:50 | Back to **Control room** | "ZoneGuard helps a supervisor. It does not replace safety equipment or machine guards. Thank you." |

## If something goes wrong

1. **The online app is slow or down:** use the local tab. It needs no internet.
2. **The local app fails too:** play `docs/demo_backup.mp4`. It shows the main steps with captions and has no sound, so you speak over it.
3. **No video either:** use the screenshots in the slides.
4. **A judge's own photo gives a wrong answer:** say "Thank you, this is a real miss. That is why we show our mistakes and why a person stays in charge."
