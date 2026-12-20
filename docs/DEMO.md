# Demo script (3 minutes)

**Before you start:** open the online app 5 minutes early, because a free server sleeps when nobody uses it. Keep the local app open in a second tab (`streamlit run app.py`). Turn the sound on and close other programs. If you can, bring a helmet and a safety vest, and test the webcam on **Gate check** in the room.

| Time | Click | Say |
|---|---|---|
| 0:00 | **Control room**. The cameras play by themselves. | "One guard cannot watch many cameras. ZoneGuard always puts the most urgent camera on the big screen. These are four simulated cameras." |
| 0:15 | Choose **తెలుగు** or **हिन्दी** for the voice. Drag the time line to the start of the **yellow part of 3 Robot cell**, then press **Play**. | "Look at the arrow. This worker wears all the gear, but walks towards a running robot. We warn before that happens, in the worker's own language." |
| 0:40 | Wait for the red plate, then **Pause** | "Now the worker is inside. A simple helmet detector would say that everything is fine. We raise our highest alert." |
| 0:50 | Turn **Robot running** off, then on again | "When the robot is stopped, the same person in the same place is allowed. The rule depends on the zone and on the machine." |
| 1:05 | Press **Floor map**, then point at Camera 4 | "Here is everybody on the floor map. Camera 4 gets covered, and a blind camera must not look like a safe camera, so it raises its own alert." |
| 1:15 | **Gate check**, press **Start the camera**. First stand there without a helmet, then put it on. | "This is the real model, live, on me. No helmet: stop. Helmet and vest: ready to go in. The picture is not saved." |
| 1:45 | **Photo check**, sample **Helmet in the hand**, then **Head hidden behind a board** | "A helmet in the hand does not count. And if nobody can see the head, we do not guess. We say: can't tell, a person should check." |
| 2:05 | **Shift report** | "At the end of the shift the supervisor gets one page that says what to fix first. It shows places, not people." |
| 2:20 | **Test results** | "This is our test on photos the model never learned from. We show what we missed and our false alarms, too." Read the numbers for "caught", "can't tell", "not noticed" and "false alarms". |
| 2:40 | **Edge simulation**, move **Cameras** up until it is overloaded | "All pictures are checked locally. Only short text alerts need to leave. This is a simulation on a laptop." |
| 2:50 | Back to **Control room** | "ZoneGuard helps a supervisor. It does not replace safety equipment or machine guards. Thank you." |

## If something goes wrong

1. **The online app is slow or down:** use the local tab. It needs no internet.
2. **The webcam does not work, or the light is bad:** skip **Gate check** and go to **Photo check**.
3. **The local app fails too:** play `docs/demo_backup.mp4`. It shows the main steps with captions and has no sound, so you speak over it.
4. **No video either:** use the screenshots in the slides.
5. **A wrong answer, live or on a judge's photo:** say "Thank you, this is a real miss. That is why we show our mistakes and why a person stays in charge."
