# 18 likely judge questions

1. **Is this model yours?** Partly. We started from YOLO26, a model already trained on everyday photos by Ultralytics. We trained it further on a public photo set (Construction-PPE, CC BY 4.0). The matching, zones, "can't tell", alerts and app are our own code.
2. **What does it miss?** Mostly small, far-away people, and bare heads more than other things. The "Test results" page shows how many we missed, and real examples.
3. **Why edge and not cloud?** Camera pictures of workers stay in the building, alerts do not wait for the internet, and only small text messages need to leave instead of full video.
4. **How is this different from other helmet detectors?** Each floor zone has its own rules, the robot switch changes them, a helmet must be on the right head, we say "can't tell" instead of guessing, and one event gives one alert.
5. **What about worker privacy?** No face recognition, no names and no worker scores. Faces are blurred on screen. Uploads stay in memory. A real factory must also inform its workers and follow the privacy law.
6. **Would it work on a real small device?** We have not tested one. We measured a laptop and only simulate an edge device. The model file uses the ONNX format, which many small devices can run. Speed must be measured there first.
7. **Are the videos real?** No. We made them from licensed photos and moved the people along planned paths. So we know the true answer for each second. They prove the alert logic, not the accuracy in a real factory.
8. **How did you stop the test from being too easy?** Lookalike photos were kept in the same part. Thresholds were chosen on validation photos. The test photos were used for the final measurement only.
9. **What happens when a head is hidden?** The answer is "can't tell" and it goes to a person. It is never counted as safe, and never as a violation.
10. **What if somebody covers the camera?** A dark or blurred picture raises its own alert, because a blind camera must not look like a safe camera.
11. **Can it stop the robot?** No, and it should not. Machine guards and certified safety sensors must do that. We only inform a supervisor.
12. **How does it know that the robot is running?** Today it is a switch in the app. In a factory this signal would come from the robot controller.
13. **Why is the feet point important?** A camera looks from the side, so the body can overlap a zone while the person stands outside. The feet show where the person really stands.
14. **How would you earn money?** Our idea, not tested yet: a monthly price per camera for small and medium factories that already have cameras. A closed product would need a paid Ultralytics licence or a model with a freer licence.
15. **How does the early warning work?** We draw a line from where the feet were one second ago to where they are now, and continue it for two seconds. If the line reaches the robot zone while the robot runs, we warn. It is a simple rule that we can explain. It can be wrong when somebody turns or stops.
16. **Can the early warning be a false alarm?** Yes. A person can walk towards the zone and stop in front of it. That is why it is HIGH and not CRITICAL, and why it ends by itself.
17. **Does the live gate store my picture?** No. One small picture at a time goes to the computer that runs the app, is checked in memory and is then replaced by the next one.
18. **Did you use AI tools to build it?** Answer honestly in your own words. The rules allow AI tools.
