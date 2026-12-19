"""ZoneGuard screens. Start with: streamlit run app.py"""
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from detector import THRESHOLDS, Detector
from edge import SAFETY_QUEUE, data_per_day, simulate_queue
from monitor import CameraMonitor, blur_faces, camera_problem, draw, summary
from rules import SEVERITY_NAME, Detection, Zone, check_scene

ROOT = Path(__file__).parent
CAMERAS = {"camera1_walkway": "Camera 1 · Conveyor hall", "camera2_assembly": "Camera 2 · Machine hall",
           "camera3_robot": "Camera 3 · Robot cell", "camera4_aisle": "Camera 4 · Storage aisle"}
PHOTOS = {"Helmet in the hand": "photo_helmet_in_hand.jpg", "Head hidden behind a board": "photo_hidden_head.jpg"}
PHOTO_ZONE = Zone("Assembly", [(0.02, 0.45), (0.98, 0.45), (0.98, 0.98), (0.02, 0.98)], ("helmet", "vest"))
ICON = {3: "🛑", 2: "⚠️", 1: "🔶"}
CLIP_FPS = 8
SHIFT_START = pd.Timestamp("2026-12-19 14:05:00")  # pretend clock for the sample clips
MAX_SIDE = 1280          # pixels; larger uploads are made smaller
MAX_VIDEO_SECONDS = 10
VIDEO_FPS = 3            # pictures per second that are checked in an uploaded video
NOTE = "Prototype. It helps a supervisor and does not replace safety equipment, machine guards or trained staff."


# ---------- loading ----------
@st.cache_resource(show_spinner="Loading the model…")
def get_detector():
    return Detector(json.loads(THRESHOLDS.read_text()))


@st.cache_resource(show_spinner="Opening the sample cameras…")
def load_clip(name):
    """Frames stay compressed as JPEG, so that four clips fit in a small server."""
    video, frames = cv2.VideoCapture(str(ROOT / "samples" / f"{name}.mp4")), []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(cv2.imencode(".jpg", frame)[1])
    stored = json.loads((ROOT / "samples" / f"{name}.json").read_text())
    found = [[Detection(label, score, tuple(box)) for label, score, box in f["found"]] for f in stored]
    return frames, found, [f["camera"] for f in stored]


@st.cache_data
def load_results(name):
    path = ROOT / "results" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def get_zones():
    """Zones of every camera. They live in this browser session and can be edited."""
    if "zones" not in st.session_state:
        saved = json.loads((ROOT / "samples" / "clips.json").read_text())
        st.session_state.zones = {n: [Zone(**z) for z in saved[n]["zones"]] for n in CAMERAS}
        st.session_state.zones["photo"] = [PHOTO_ZONE]
    return st.session_state.zones


def replay(name, robot_running):
    """Run the live rules over the stored detections. Returns (people per frame, alerts)."""
    frames, found, problems = load_clip(name)
    size = cv2.imdecode(frames[0], 1).shape[1::-1]
    monitor = CameraMonitor(CAMERAS[name].split(" ·")[0], get_zones()[name], CLIP_FPS)
    people = [monitor.step(n / CLIP_FPS, f, size, robot_running, p)[0] for n, (f, p) in enumerate(zip(found, problems))]
    return people, monitor.log.alerts


def clock(seconds):
    return (SHIFT_START + pd.Timedelta(seconds=seconds)).strftime("%H:%M:%S")


def show(image, caption=None):
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=caption, width="stretch")


def alert_line(alert, now):
    state = "active now" if alert.end is None or alert.end > now else f"ended {clock(alert.end)}"
    text = f"**{SEVERITY_NAME[alert.severity]}** · {alert.who}, {alert.text}, {alert.zone}, {alert.camera}, {clock(alert.start)} · {state}"
    {3: st.error, 2: st.warning, 1: st.info}[alert.severity](text, icon=ICON[alert.severity])


# ---------- screens ----------
def control_room():
    st.title("Who needs help right now?")
    st.caption("Four simulated cameras. People and gear were detected beforehand (pre-recorded result); "
               "the safety rules run live, so every switch works at once.")
    a, b, c = st.columns([1.1, 1.4, 1.5], vertical_alignment="center")
    playing = st.session_state.get("playing", False)
    a.button("⏸ Pause" if playing else "▶ Play the cameras", type="primary", width="stretch", key="play_button",
             on_click=lambda: st.session_state.update(playing=not playing))
    robot = b.toggle("Robot is running", value=True, key="robot", help="When the robot stops, its zone follows the normal gear rules.")
    voice = c.selectbox("Spoken alert", ["Off", "English", "हिन्दी", "తెలుగు"], label_visibility="collapsed",
                        format_func=lambda v: f"🔈 Spoken alert: {v}")
    cameras_live(robot, voice, playing)


def cameras_live(robot, voice, playing):
    results = {name: replay(name, robot) for name in CAMERAS}
    last = len(load_clip("camera1_walkway")[0]) - 1

    @st.fragment(run_every=0.5 if playing else None)
    def screen():
        n = st.session_state.get("frame", 80)  # start at a moment where something happens
        if playing:
            n = (n + 4) % (last + 1)
            st.session_state.frame = n
        now = n / CLIP_FPS
        begun = [(name, al) for name, (_, alerts) in results.items() for al in alerts if al.start <= now]
        active = [(name, al) for name, al in begun if al.end is None or al.end > now]
        worst = {name: max((al.severity for c, al in active if c == name), default=0) for name in CAMERAS}
        order = sorted(CAMERAS, key=lambda name: -worst[name])  # most serious camera first

        left, right = st.columns([1.7, 1])
        with left:
            show(camera_picture(order[0], n, results, robot), camera_caption(order[0], worst))
        with right:
            st.subheader(f"Alerts · {clock(now)}")
            if not active:
                st.success("No active alerts", icon="✅")
            for _, alert in sorted(active, key=lambda x: (-x[1].severity, -x[1].start)):
                alert_line(alert, now)
            for _, alert in begun:
                if alert.end is not None and alert.end <= now:
                    alert_line(alert, now)
            unsafe = sum((min(al.end, now) if al.end is not None else now) - al.start for _, al in begun)
            checks = sum(bool(p.unclear) for people, _ in results.values() for p in people[n])
            x, y = st.columns(2)
            x.metric("Unsafe time so far", f"{unsafe:.0f} s", help="All alert times added together.")
            y.metric("Needs a person to check", checks, help="People for whom the system honestly cannot tell.")
            if voice != "Off" and active:
                kind = max((al for _, al in active), key=lambda al: al.severity).kind
                code = {"English": "en", "हिन्दी": "hi", "తెలుగు": "te"}[voice]
                st.audio(str(ROOT / "sounds" / f"{code}_{kind}.mp3"), autoplay=True)
        for column, name in zip(st.columns(3), order[1:]):
            with column:
                show(camera_picture(name, n, results, robot), camera_caption(name, worst))

    screen()


def camera_picture(name, n, results, robot):
    frame = cv2.imdecode(load_clip(name)[0][n], 1)
    return draw(frame, results[name][0][n], get_zones()[name], robot)


def camera_caption(name, worst):
    level = worst[name]
    return f"{ICON[level]} {SEVERITY_NAME[level]} · {CAMERAS[name]}" if level else f"✅ {CAMERAS[name]}"


def check_photo():
    st.title("Check a photo or short video")
    st.caption("This page runs the real model now, on the computer that runs this app. "
               "Your file stays in memory, is never saved and goes to no other service.")
    choice = st.segmented_control("Sample", [*PHOTOS, "My own file"], default=next(iter(PHOTOS)), label_visibility="collapsed")
    robot = st.session_state.get("robot", True)
    if choice != "My own file":
        if choice:
            photo_result(cv2.imread(str(ROOT / "samples" / PHOTOS[choice])), robot)
        return

    file = st.file_uploader(f"JPG or PNG photo, or MP4 video (up to 25 MB, first {MAX_VIDEO_SECONDS} seconds)")
    if file is None:
        return
    kind = file.name.lower().rsplit(".", 1)[-1]
    if kind in ("jpg", "jpeg", "png"):
        image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st.error("This photo cannot be read. It may be damaged. Please try another one.")
        else:
            photo_result(shrink(image), robot)
    elif kind == "mp4":
        video_result(file.getvalue(), robot)
    else:
        st.error("This file type does not work here. Please use a JPG or PNG photo, or an MP4 video.")


def shrink(image):
    scale = MAX_SIDE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def photo_result(image, robot):
    zones = get_zones()["photo"]
    found, model_ms = get_detector().detect(image)
    people = check_scene(found, zones, image.shape[1::-1], robot)
    for number, person in enumerate(people, 1):
        person.id = number
    left, right = st.columns([1.5, 1])
    with left:
        show(draw(image, people, zones, robot), "Faces are blurred automatically.")
    with right:
        problem = camera_problem(image)
        if problem:
            st.warning(f"The camera view is not reliable: {problem}.", icon="🔶")
        if not people:
            st.info("No people found in this picture.", icon="🔍")
        bad, check = sum(bool(p.problems) for p in people), sum(bool(p.unclear and not p.problems) for p in people)
        if bad:
            st.error(f"{bad} of {len(people)} people with a safety problem", icon="⚠️")
        if check:
            st.warning(f"{check} of {len(people)} people need a person to check", icon="❔")
        if people and not bad and not check:
            st.success("No problem found for the rules of this zone", icon="✅")
        for person in people:
            row = summary(person)
            with st.container(border=True):
                st.markdown(f"**Person {row['Person']}** · {row['Result']}")
                st.markdown(f"Helmet: {row['Helmet']}  \nVest: {row['Vest']}  \nZone: {row['Zone']}")
                if row["Why"] != "-":
                    st.caption(f"Why: {row['Why']}")
        st.caption(f"The model needed {model_ms:.0f} ms for this picture on this server.")
    with st.expander("Change the zones and rules for this photo"):
        blur_faces(image, people)
        zone_editor("photo", image)


def video_result(data, robot):
    video = cv2.VideoCapture(io.BytesIO(data), cv2.CAP_FFMPEG, [])  # read from memory, not from disk
    fps = video.get(cv2.CAP_PROP_FPS) or 0
    if not video.isOpened() or fps <= 0:
        st.error("This video cannot be read. Please try another MP4 file.")
        return
    step, zones = max(round(fps / VIDEO_FPS), 1), get_zones()["photo"]
    monitor, bar, n, worst, pictures = CameraMonitor("Your video", zones, fps / step), st.progress(0.0, "Checking the video…"), 0, (-1, None), 0
    while n < MAX_VIDEO_SECONDS * fps:
        ok, frame = video.read()
        if not ok:
            break
        if n % step == 0:
            frame = shrink(frame)
            problem = camera_problem(frame)
            found = [] if problem else get_detector().detect(frame)[0]
            people, _ = monitor.step(n / fps, found, frame.shape[1::-1], robot, problem)
            pictures += 1
            problems = sum(bool(p.problems) for p in people)
            if problems > worst[0]:
                worst = problems, draw(frame, people, zones, robot)
            bar.progress(min(n / (MAX_VIDEO_SECONDS * fps), 1.0), "Checking the video…")
        n += 1
    bar.empty()
    if worst[1] is None:
        st.error("This video has no readable pictures. Please try another MP4 file.")
        return
    left, right = st.columns([1.5, 1])
    with left:
        show(worst[1], "The moment with the most problems. Faces are blurred automatically.")
    with right:
        st.caption(f"Checked {pictures} pictures from the first {n / fps:.0f} seconds.")
        if not monitor.log.alerts:
            st.success("No alerts in this video", icon="✅")
        for al in monitor.log.alerts:
            end = f"until second {al.end:.1f}" if al.end is not None else "until the end"
            st.warning(f"**{SEVERITY_NAME[al.severity]}** · {al.who}, {al.text}, {al.zone}, from second {al.start:.1f} {end}", icon=ICON[al.severity])


def zone_editor(key, image):
    """Change the rules of each zone, or draw a new zone by clicking its corners on the picture."""
    zones = get_zones()[key]
    for i, zone in enumerate(list(zones)):
        name, needs, robot, remove = st.columns([1.2, 2, 1.4, 0.8], vertical_alignment="center")
        name.markdown(f"**{zone.name}**")
        new_needs = tuple(needs.pills("Required gear", ["helmet", "vest"], selection_mode="multi", default=list(zone.needs),
                                      key=f"needs_{key}_{i}_{zone.name}", label_visibility="collapsed"))
        new_robot = robot.checkbox("Robot zone", zone.robot, key=f"robot_{key}_{i}_{zone.name}")
        if remove.button("Delete", key=f"delete_{key}_{i}"):
            zones.pop(i)
            st.rerun()
        if (new_needs, new_robot) != (zone.needs, zone.robot):
            zone.needs, zone.robot = new_needs, new_robot
            st.rerun()

    corners = st.session_state.setdefault(f"corners_{key}", [])
    st.markdown("**Draw a new zone:** click its corners on the floor, then save.")
    picture = draw(image, [], zones, True)
    height, width = picture.shape[:2]
    points = [(int(x * width), int(y * height)) for x, y in corners]
    if len(points) > 1:
        cv2.polylines(picture, [np.array(points)], len(points) > 2, (0, 220, 255), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(picture, point, 6, (0, 220, 255), -1, cv2.LINE_AA)
    click = streamlit_image_coordinates(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), key=f"click_{key}_{len(zones)}", use_column_width="always")
    if click and click["unix_time"] != st.session_state.get(f"last_{key}"):
        st.session_state[f"last_{key}"] = click["unix_time"]
        corners.append((click["x"] / click["width"], click["y"] / click["height"]))
        st.rerun()
    name, save, clear = st.columns([2, 1, 1], vertical_alignment="bottom")
    title = name.text_input("Zone name", f"Zone {len(zones) + 1}", key=f"name_{key}_{len(zones)}", max_chars=20).strip()
    if save.button("Save zone", key=f"save_{key}", disabled=len(corners) < 3, width="stretch"):
        if not title or title in [z.name for z in zones]:
            st.error("Please give this zone a new name of its own.")
        else:
            zones.append(Zone(title, list(corners), ("helmet",)))
            corners.clear()
            st.rerun()
    if clear.button("Clear corners", key=f"clear_{key}", width="stretch"):
        corners.clear()
        st.rerun()


def zones_page():
    st.title("Every zone has its own rules")
    st.caption("Change a rule or draw a new zone. The control room uses it at once. Changes last until you close this page.")
    name = st.selectbox("Camera", list(CAMERAS), index=2, format_func=CAMERAS.get)
    image = cv2.imdecode(load_clip(name)[0][0], 1)
    blur_faces(image, replay(name, True)[0][0])
    zone_editor(name, image)


def history():
    st.title("Alert history")
    st.caption("All alerts from the sample cameras. The clock is simulated. A supervisor can mark each one.")
    alerts = [al for name in CAMERAS for al in replay(name, st.session_state.get("robot", True))[1]]
    alerts.sort(key=lambda a: a.start)
    if not alerts:
        st.info("No alerts with the current zones and rules.")
        return
    marks = st.session_state.setdefault("marks", {})
    rows = pd.DataFrame([{
        "Time": clock(a.start), "Severity": f"{ICON[a.severity]} {SEVERITY_NAME[a.severity]}", "What": a.text, "Who": a.who,
        "Zone": a.zone, "Camera": a.camera, "Seconds": round((a.end if a.end is not None else 14) - a.start, 1),
        "Supervisor": marks.get((a.camera, a.who, a.kind, a.start), "not checked")} for a in alerts])
    edited = st.data_editor(rows, hide_index=True, disabled=[c for c in rows if c != "Supervisor"], width="stretch", column_config={
        "Supervisor": st.column_config.SelectboxColumn(options=["not checked", "correct", "false alarm"], required=True)})
    for a, mark in zip(alerts, edited["Supervisor"]):
        marks[(a.camera, a.who, a.kind, a.start)] = mark
    a, b, c = st.columns(3)
    a.metric("Alerts", len(alerts))
    b.metric("Marked correct", int((edited["Supervisor"] == "correct").sum()))
    c.metric("Marked false alarm", int((edited["Supervisor"] == "false alarm").sum()))
    st.subheader("Unsafe seconds per zone")
    st.bar_chart(edited.groupby("Zone")["Seconds"].sum(), horizontal=True, color="#4FB3BF", height=220)
    st.download_button("Download as CSV", edited.to_csv(index=False).encode("utf-8-sig"), "alerts.csv", "text/csv")


def results_page():
    st.title("How good is it, and where does it fail?")
    test = load_results("test")
    if not test:
        st.info("The test has not been run yet.")
        return
    st.caption(f"Measured once on {test['photos']} photos that the model never saw during training.")
    v = test["violations"]
    for column, kind in zip(st.columns(2), ("helmet", "vest")):
        r = v[kind]
        with column.container(border=True):
            st.subheader(f"People without a {kind}")
            st.metric("Caught", f"{r['caught']} of {r['people_without']}")
            st.markdown(f"❌ **Missed: {r['people_without'] - r['caught']}** (called “wearing”: {r['missed_called_wearing']}, "
                        f"“can't tell”: {r['missed_cant_tell']}, person not found: {r['missed_person_not_found']})  \n"
                        f"🔔 **False alarms: {r['false_alarms_on_wearers'] + r['false_alarms_other']}**, of which "
                        f"{r['false_alarms_on_wearers']} on {r['people_wearing']} people who wear one  \n"
                        f"❔ Answered “can't tell”: {r['cant_tell']} of {r['judged_people']} people found")

    st.subheader("Where it gets harder")
    st.dataframe(pd.DataFrame([{
        "Situation": title, "No helmet: caught": f"{h['helmet']['caught']} of {h['helmet']['people_without']}",
        "No vest: caught": f"{h['vest']['caught']} of {h['vest']['people_without']}",
        "False alarms": sum(h[k]["false_alarms_on_wearers"] + h[k]["false_alarms_other"] for k in h)}
        for title, h in test["hard"].items()]), hide_index=True, width="stretch")

    st.caption("Dark and blurred versions were made from the same test photos.")

    mistakes = load_results("mistakes/chosen")
    if mistakes:
        st.subheader("Real mistakes")
        for column, m in zip(st.columns(len(mistakes)), mistakes):
            column.image(str(ROOT / "results" / "mistakes" / m["file"]), width="stretch")
            column.caption(f"Truth: {m['gear']} {m['truth']}. Model: {m['model']}. {m['reason']}")

    with st.expander("Scores for each thing the model looks for"):
        st.dataframe(pd.DataFrame([{"Looks for": n.replace("_", " "), "Precision": c["precision"], "Recall": c["recall"],
                                    "mAP50": c["ap50"], "Examples": c["boxes"]} for n, c in test["per_class"].items()]),
                     hide_index=True, width="stretch", column_config={k: st.column_config.NumberColumn(format="percent") for k in ("Precision", "Recall", "mAP50")})
        st.caption(f"Mean mAP50: {test['map50']:.1%}. Precision: how often a find is right. Recall: how much of the real things is found.")

    clips = load_results("clips")
    if clips:
        st.subheader("Video alerts against the answer key")
        a, b, c = st.columns(3)
        a.metric("Events that raised an alert", f"{clips['caught']} of {clips['events']}")
        b.metric("Repeated alerts", clips["repeated_alerts"])
        c.metric("False alerts", clips["false_alerts"])
        st.caption("Four short synthetic clips made by us. This shows that the alert logic works; it is too small to prove accuracy.")

    st.subheader("Speed")
    rows = []
    for place in ("cpu", "gpu"):
        r = load_results(f"latency_{place}")
        if r:
            rows += [{"Hardware": r["hardware"], "Step": s, "Typical (median)": t["median_ms"], "Slow case (95th percentile)": t["p95_ms"]}
                     for s, t in r["ppe"].items()]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            k: st.column_config.NumberColumn(format="%.1f ms") for k in ("Typical (median)", "Slow case (95th percentile)")})
        st.caption("Measured on a laptop. This is a simulation, not the speed of a small edge device.")


def edge_page():
    st.title("One small computer, many cameras")
    st.caption("A simulation. Move the sliders to see when the computer falls behind and starts to skip pictures.")
    left, right = st.columns(2)
    place = left.segmented_control("Computer", ["cpu", "gpu"], default="cpu", format_func={"cpu": "Laptop processor", "gpu": "Laptop graphics card"}.get) or "cpu"
    model = right.segmented_control("Model", ["ppe", "ppe_n"], default="ppe", format_func={"ppe": "Accurate (used here)", "ppe_n": "Fast"}.get) or "ppe"
    latency, choice = load_results(f"latency_{place}"), load_results("model_choice")
    measured = latency[model]["total"]["median_ms"]
    v = choice["ppe_s960" if model == "ppe" else "ppe_n"]["violations"]
    st.caption(f"This model needs {measured:.0f} ms per picture on {latency['hardware']}. On the validation photos it caught "
               f"{v['helmet']['caught']} of {v['helmet']['people_without']} people without a helmet and "
               f"{v['vest']['caught']} of {v['vest']['people_without']} without a vest.")
    cameras = left.slider("Cameras", 1, 64, 3)
    fps = left.slider("Pictures per second from each camera", 1, 15, 2)
    slower = right.slider("How many times slower than this laptop is the edge device?", 1, 10, 1, help="Our assumption. Measure a real device before buying it.")
    mbps = right.slider("Video stream per camera (megabits per second, assumption)", 1, 8, 4)
    r = simulate_queue(cameras, fps, measured * slower)
    a, b, c = st.columns(3)
    a.metric("Pictures skipped", f"{r['dropped_percent']:.0f} %")
    b.metric("Typical wait for a result", f"{r['delay_ms']:.0f} ms")
    c.metric("Computer busy", f"{r['busy_percent']:.0f} %")
    if r["dropped_percent"] > 0:
        st.warning(f"Overloaded. At most {SAFETY_QUEUE} pictures wait; older ones are skipped, so alerts stay up to date.", icon="⚠️")
    else:
        st.success("It keeps up with all cameras.", icon="✅")

    st.subheader("What leaves the factory each day")
    example = json.dumps({"what": "no helmet", "who": "Person 2", "zone": "Assembly", "camera": "Camera 3", "start": "14:05:12", "end": "14:05:20", "severity": "HIGH"})
    per_camera = st.slider("Alerts per camera per day (assumption)", 10, 1000, 100, step=10)
    video, alerts = data_per_day(cameras, mbps, per_camera, len(example))
    a, b = st.columns(2)
    a.metric("If full video went to the cloud", f"{video:,.0f} GB")
    b.metric("With ZoneGuard: text alerts only", f"{alerts:.2f} MB")
    st.caption("One alert as it would be sent:")
    st.code(example, language="json", wrap_lines=True)


def about():
    st.title("How it works")
    st.markdown("""
1. **Find.** A small AI model finds people, helmets, vests, bare heads, bodies without a vest, and forklifts.
2. **Link.** Plain rules connect each item to the right person. A helmet counts only on the head, not in the hand.
3. **Be honest.** Each answer is *wearing*, *missing* or *can't tell*. "Can't tell" goes to a human.
4. **Place.** The point where the feet touch the floor decides the zone, and each zone has its own rules.
5. **Alert once.** A problem must be seen in most pictures of one second. Then one alert starts, and it ends when the problem ends.

**Privacy.** Pictures are checked on the computer that runs this app and go to no other service. When you use the online version,
that computer is the web server. Uploads stay in memory and are not saved. Faces are blurred. There is no face recognition, no names and no worker scores.

**Limits.** The model learned from 700 photos, some of them computer-made. Feet and distance are judged from a flat picture.
It must be tested with photos from the real site before use.

**Credits.** Photos: Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://docs.ultralytics.com/datasets/detect/construction-ppe);
we cut out people and put them in new scenes. Model: fine-tuned from Ultralytics YOLO26 (AGPL-3.0). Hackday 2.0, problem IND04.
""")


st.set_page_config("ZoneGuard", "🦺", layout="wide")
st.html("<style>.block-container {padding-top: 4rem; padding-bottom: 2rem}</style>")
page = st.navigation([
    st.Page(control_room, title="Control room", icon="📺", default=True),
    st.Page(check_photo, title="Check a photo", icon="🔍", url_path="check"),
    st.Page(zones_page, title="Zones and rules", icon="📐", url_path="zones"),
    st.Page(history, title="Alert history", icon="🔔", url_path="history"),
    st.Page(results_page, title="Honest results", icon="📊", url_path="results"),
    st.Page(edge_page, title="Edge simulation", icon="💻", url_path="edge"),
    st.Page(about, title="How it works", icon="💡", url_path="about"),
], position="top")
page.run()
st.divider()
st.caption(f"🦺 {NOTE} Sample scenes are synthetic. Hackday 2.0 · IND04")
