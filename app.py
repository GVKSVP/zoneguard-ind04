"""ZoneGuard screens. Start with: streamlit run app.py"""
import base64
import io
import json
import os
import tempfile
from html import escape
from pathlib import Path

import cv2
import numpy as np
import imageio_ffmpeg
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from detector import THRESHOLDS, Detector
from edge import SAFETY_QUEUE, data_per_day, simulate_queue
from monitor import ANSWER, CANT_TELL, CameraMonitor, blur_faces, camera_problem, draw, level_of, short_reasons, summary
from report import NAME, priorities, report_html, seconds_ahead, unsafe_seconds
from rules import MISSING, SEVERITY, SEVERITY_NAME, WEARING, Detection, Zone, check_scene

ROOT = Path(__file__).parent
CAMERAS = {"camera1_walkway": "Conveyor hall", "camera2_assembly": "Machine hall", "camera3_robot": "Robot cell", "camera4_aisle": "Storage aisle"}
NUMBER = {name: i for i, name in enumerate(CAMERAS, 1)}
PHOTOS = {"Helmet in the hand": "photo_helmet_in_hand.jpg", "Head hidden behind a board": "photo_hidden_head.jpg"}
PHOTO_ZONE = Zone("Assembly", [(0.02, 0.45), (0.98, 0.45), (0.98, 0.98), (0.02, 0.98)], ("helmet", "vest"))
GATE_ZONE = Zone("Gate", [(0, 0), (1, 0), (1, 1), (0, 1)], ("helmet", "vest"))
VOICES = {"Off": None, "English": "en", "हिन्दी": "hi", "తెలుగు": "te"}
CLIP_FPS, CLIP_SECONDS = 8, 14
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
    monitor = CameraMonitor(f"Camera {NUMBER[name]}", get_zones()[name], CLIP_FPS)
    people = [monitor.step(n / CLIP_FPS, f, size, robot_running, p)[0] for n, (f, p) in enumerate(zip(found, problems))]
    return people, monitor.log.alerts


def clock(seconds):
    return (SHIFT_START + pd.Timedelta(seconds=seconds)).strftime("%H:%M:%S")


def show(image, caption=None):
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=caption, width="stretch")


def notice(sign, title, text="", level=0):
    """A message with a safety sign. Level 3 is red, 1 and 2 are yellow, 0 is grey."""
    st.html(f'<div class="notice level{level}"><img src="app/static/signs/{sign}.svg" alt=""><div><b>{escape(title)}</b><p>{escape(text)}</p></div></div>')


def table(headings, rows):
    """A plain table. A cell can be a text or (text, level)."""
    cell = lambda c: f'<td class="level{c[1]}">{escape(c[0])}' if isinstance(c, tuple) else f"<td>{escape(str(c))}"
    st.html('<div class="scroll"><table class="plain"><tr>' + "".join(f"<th>{escape(h)}" for h in headings)
            + "".join("<tr>" + "".join(map(cell, row)) for row in rows) + "</table></div>")


def gear_cell(answer):
    return ANSWER.get(answer, CANT_TELL), 2 if answer == MISSING else 0


def browser_part(name):
    """A part of a page that runs in the browser. Its files are in the folder `screens`."""
    files = {kind: (ROOT / "screens" / f"{name}.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js")}
    return st.components.v2.component(f"zoneguard_{name}", **files)


# ---------- screens ----------
def control_room():
    a, b = st.columns([1, 1.6], vertical_alignment="center")
    robot = a.toggle("Robot is running", value=True, key="robot", help="When the robot stops, its zone follows the normal gear rules.")
    voice = b.segmented_control("Spoken alert", list(VOICES), default="Off", label_visibility="collapsed",
                                format_func=lambda v: "Voice off" if v == "Off" else v)
    browser_part("control_room")(data=wall_data(robot, VOICES.get(voice)), key="wall")
    st.caption("Four simulated cameras. Detections were made beforehand; the safety rules run live, so the robot switch and the zones page take effect at once.")


def wall_data(robot, voice):
    """Everything the video wall shows. All safety decisions are already made here."""
    saved, cameras = json.loads((ROOT / "samples" / "clips.json").read_text()), {}
    for name, place in CAMERAS.items():
        people, alerts = replay(name, robot)
        cameras[name] = {
            "number": NUMBER[name], "place": place, "horizon": saved[name]["horizon"],
            "zones": [{"name": z.name, "points": z.points, "robot": z.robot} for z in get_zones()[name]],
            "people": [[{"id": p.id, "box": [round(v) for v in p.box], "level": level_of(p), "why": ", ".join(short_reasons(p)),
                         "unclear": bool(p.unclear), "approach": any(kind == "approach" for kind, _ in p.problems)}
                        for p in frame] for frame in people],
            "alerts": [{"id": f"{name} {a.who} {a.kind} {a.start}", "kind": a.kind, "name": SEVERITY_NAME[a.severity].capitalize(), "headline": NAME[a.kind],
                        "severity": a.severity, "who": a.who, "zone": a.zone, "camera": a.camera, "start": a.start,
                        "end": a.end, "seconds_ahead": seconds_ahead(alerts, a)} for a in alerts]}
    return {"cameras": cameras, "robot": robot, "voice": voice, "fps": CLIP_FPS, "seconds": CLIP_SECONDS, "size": [960, 640],
            "start": 4, "clock_start": int(SHIFT_START.timestamp())}


def live_gate():
    st.title("Gate check")
    st.caption("Stand in front of the camera with a helmet and a safety vest. The model checks you live. "
               "Pictures go only to the computer that runs this app, stay in memory and are not saved. Please ask everyone in view first.")
    live_check()


@st.fragment
def live_check():
    view, answer = st.columns([1.5, 1])
    with view:
        browser_part("gate")(data=st.session_state.get("gate"), key="gate_camera", on_photo_change=check_gate_photo, on_on_change=gate_switched)
    result = st.session_state.get("gate")
    with answer:
        if not result:
            notice("camera", "Camera is off", "Press the button and allow the camera.")
            return
        people = result["people"]
        if not people:
            notice("check", "Nobody in view", "Stand in front of the camera.")
        elif any(MISSING in (p["helmet"], p["vest"]) for p in people):
            no_helmet = any(p["helmet"] == MISSING for p in people)
            no_vest = any(p["vest"] == MISSING for p in people)
            notice("robot", "Stop", "Put on your " + " and ".join(["helmet"] * no_helmet + ["safety vest"] * no_vest) + ".", 3)
        elif all(p["helmet"] == p["vest"] == WEARING for p in people):
            notice("ok", "Ready to go in", "Helmet and vest are on.")
        else:
            notice("check", "A person must check", "The camera cannot see everything. Step back or turn to the camera.", 2)
        if people:
            table(["Person", "Helmet", "Vest"], [[i, gear_cell(p["helmet"]), gear_cell(p["vest"])] for i, p in enumerate(people, 1)])
        st.caption(f"The model needed {result['ms']:.0f} ms for this picture on this computer. No real gate is connected.")


def gate_switched():
    st.session_state.pop("gate", None)


def check_gate_photo():
    """Judge the picture that the browser just sent."""
    photo = st.session_state.gate_camera.photo
    image = cv2.imdecode(np.frombuffer(base64.b64decode(photo["jpeg"]), np.uint8), cv2.IMREAD_COLOR)
    found, ms = get_detector().detect(image)
    people = check_scene(found, [GATE_ZONE], image.shape[1::-1], False)
    st.session_state.gate = {
        "number": photo["number"], "size": image.shape[1::-1], "ms": ms,
        "people": [{"box": p.box, "helmet": p.helmet, "vest": p.vest,
                    "state": "PROBLEM" if MISSING in (p.helmet, p.vest) else "OK" if p.helmet == p.vest == WEARING else "CHECK"} for p in people]}


def check_photo():
    st.title("Photo check")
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
            notice("camera", "Camera view is not reliable", f"{problem.capitalize()}.", 1)
        bad, check = sum(bool(p.problems) for p in people), sum(bool(p.unclear and not p.problems) for p in people)
        if not people:
            notice("check", "No people found", "There is nobody to judge in this picture.")
        if bad:
            worst = max((kind for p in people for kind, _ in p.problems), key=SEVERITY.get)
            notice(worst, f"{bad} of {len(people)} people with a safety problem", "Look at the table below.", SEVERITY[worst])
        if check:
            notice("check", f"{check} of {len(people)} people need a human check", "The picture does not show enough to decide.")
        if people and not bad and not check:
            notice("ok", "No problem found", "Everybody follows the rules of this zone.")
        if people:
            rows = [summary(p) for p in people]
            table(["Person", "Helmet", "Vest", "Zone"], [[r["Person"], gear_cell(p.helmet), gear_cell(p.vest), r["Zone"]] for p, r in zip(people, rows)])
            for r in rows:
                if r["Why"] != "-":
                    st.caption(f"Person {r['Person']}: {r['Why']}")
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
    step = max(round(fps / VIDEO_FPS), 1)            # check this many frames per second
    out_fps = min(round(fps) or VIDEO_FPS, 15)       # frames per second of the played-back copy
    out_step = max(round(fps / out_fps), 1)
    zones = get_zones()["photo"]
    monitor, bar, n, people, pictures, frames = CameraMonitor("Your video", zones, fps / step), st.progress(0.0, "Checking the video…"), 0, [], 0, []
    while n < MAX_VIDEO_SECONDS * fps:
        ok, frame = video.read()
        if not ok:
            break
        frame = shrink(frame)
        if n % step == 0:  # run the model only this often; between these frames the boxes are held
            problem = camera_problem(frame)
            found = [] if problem else get_detector().detect(frame)[0]
            people, _ = monitor.step(n / fps, found, frame.shape[1::-1], robot, problem)
            pictures += 1
            bar.progress(min(n / (MAX_VIDEO_SECONDS * fps), 1.0), "Checking the video…")
        if n % out_step == 0:  # keep this frame for the played-back copy, with boxes and blurred faces
            frames.append(draw(frame, people, zones, robot))
        n += 1
    bar.empty()
    if not frames:
        st.error("This video has no readable pictures. Please try another MP4 file.")
        return
    left, right = st.columns([1.5, 1])
    with left:
        clip = encode_video(frames, out_fps)
        if clip:
            st.video(clip)
            st.caption("Your video, with the boxes. Faces are blurred. It is checked in memory and is not saved.")
        else:
            show(frames[0], "Faces are blurred automatically.")
    with right:
        st.caption(f"Checked {pictures} pictures from the first {n / fps:.0f} seconds. The boxes change {VIDEO_FPS} times a second.")
        if not monitor.log.alerts:
            notice("ok", "No alarms in this video")
        for al in monitor.log.alerts:
            end = f"until second {al.end:.1f}" if al.end is not None else "until the end"
            notice(al.kind, NAME[al.kind], f"{al.who}, {al.zone}, from second {al.start:.1f} {end}", al.severity)


def encode_video(frames, fps):
    """H.264 bytes a browser can play. Made in a temporary file that is deleted at once; the upload is never saved."""
    height, width = frames[0].shape[:2]
    width, height = width // 2 * 2, height // 2 * 2  # H.264 needs even sides
    handle, path = tempfile.mkstemp(suffix=".mp4")
    os.close(handle)
    try:
        writer = imageio_ffmpeg.write_frames(path, (width, height), fps=fps, codec="libx264", quality=7,
                                             macro_block_size=1, pix_fmt_in="bgr24", output_params=["-movflags", "+faststart"])
        writer.send(None)
        for frame in frames:
            writer.send(np.ascontiguousarray(frame[:height, :width]).tobytes())
        writer.close()
        return Path(path).read_bytes()
    except Exception:
        return None  # if the encoder is missing, fall back to a still picture
    finally:
        os.unlink(path)


def zone_editor(key, image):
    """Change the rules of each zone, or draw a new zone by clicking its corners on the picture."""
    zones = get_zones()[key]
    left, right = st.columns([1.7, 1])
    for i, zone in enumerate(list(zones)):
        with right.container(border=True):
            name, remove = st.columns([3, 1], vertical_alignment="center")
            name.markdown(f"**{zone.name}**")
            if remove.button("Delete", key=f"delete_{key}_{i}"):
                zones.pop(i)
                st.rerun()
            needs, robot = st.columns(2, vertical_alignment="center")
            new_needs = tuple(needs.pills("Required gear", ["helmet", "vest"], selection_mode="multi", default=list(zone.needs),
                                          key=f"needs_{key}_{i}_{zone.name}", label_visibility="collapsed"))
            new_robot = robot.checkbox("Robot zone", zone.robot, key=f"robot_{key}_{i}_{zone.name}")
            if (new_needs, new_robot) != (zone.needs, zone.robot):
                zone.needs, zone.robot = new_needs, new_robot
                st.rerun()

    corners = st.session_state.setdefault(f"corners_{key}", [])
    picture = draw(image, [], zones, True)
    height, width = picture.shape[:2]
    points = [(int(x * width), int(y * height)) for x, y in corners]
    if len(points) > 1:
        cv2.polylines(picture, [np.array(points)], len(points) > 2, (0, 183, 242), 3, cv2.LINE_AA)
    for point in points:
        cv2.circle(picture, point, 7, (0, 183, 242), -1, cv2.LINE_AA)
    with left:
        click = streamlit_image_coordinates(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), key=f"click_{key}_{len(zones)}", use_column_width="always")
    if click and click["unix_time"] != st.session_state.get(f"last_{key}"):
        st.session_state[f"last_{key}"] = click["unix_time"]
        corners.append((click["x"] / click["width"], click["y"] / click["height"]))
        st.rerun()
    with right.container(border=True):
        st.markdown("**New zone.** Click its corners on the floor, then save.")
        title = st.text_input("Zone name", f"Zone {len(zones) + 1}", key=f"name_{key}_{len(zones)}", max_chars=20).strip()
        save, clear = st.columns(2)
        if save.button("Save zone", key=f"save_{key}", type="primary", disabled=len(corners) < 3, width="stretch"):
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
    st.title("Zones and rules")
    st.caption("Change a rule or draw a new zone. The control room uses it at once. Changes last until you close this page.")
    name = st.selectbox("Camera", list(CAMERAS), index=2, format_func=lambda n: f"{NUMBER[n]}  {CAMERAS[n]}")
    image = cv2.imdecode(load_clip(name)[0][0], 1)
    blur_faces(image, replay(name, True)[0][0])
    zone_editor(name, image)


def history():
    st.title("Shift report")
    st.caption("Made from all alerts of the sample cameras. The clock is simulated. The printed report shows places, not people.")
    alerts = [al for name in CAMERAS for al in replay(name, st.session_state.get("robot", True))[1]]
    alerts.sort(key=lambda a: a.start)
    if not alerts:
        st.info("No alerts with the current zones and rules.")
        return
    st.subheader("Fix these first")
    table(["", "Problem", "Where", "Unsafe time", "What to do"],
          [[i, fix["what"], fix["where"], f"{fix['seconds']:.0f} s", fix["advice"]] for i, fix in enumerate(priorities(alerts, CLIP_SECONDS), 1)])
    st.download_button("Download the report to print", report_html(alerts, CLIP_SECONDS, clock, NOTE), "shift_report.html", "text/html", type="primary")

    st.subheader("All alerts")
    st.caption("A supervisor can mark each alert.")
    marks = st.session_state.setdefault("marks", {})
    rows = pd.DataFrame([{
        "Time": clock(a.start), "Severity": SEVERITY_NAME[a.severity].capitalize(), "What": a.text, "Who": a.who,
        "Zone": a.zone, "Camera": a.camera, "Seconds": round((CLIP_SECONDS if a.end is None else a.end) - a.start, 1),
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
    st.bar_chart(pd.Series(unsafe_seconds(alerts, CLIP_SECONDS, lambda a: a.zone), name="Unsafe seconds"), horizontal=True, color="#5aa9df", height=220)
    st.download_button("Download as CSV", edited.to_csv(index=False).encode("utf-8-sig"), "alerts.csv", "text/csv")


def results_page():
    st.title("Test results")
    test = load_results("test")
    if not test:
        st.info("The test has not been run yet.")
        return
    st.caption(f"Measured once on {test['photos']} photos that the model never saw during training.")
    for column, kind in zip(st.columns(2), ("helmet", "vest")):
        r = test["violations"][kind]
        wrong, unsure = r["missed_called_wearing"] + r["missed_person_not_found"], r["missed_cant_tell"]
        with column:
            st.subheader(f"{r['people_without']} people without a {kind}")
            squares = "".join(f'<i class="{name}"></i>' * count for name, count in (("caught", r["caught"]), ("unsure", unsure), ("missed", wrong)))
            st.html(f'<div class="people">{squares}</div><p class="key"><i class="caught"></i><b>{r["caught"]} caught</b><i class="unsure"></i>{unsure} "can\'t tell", '
                    f'sent to a human<i class="missed"></i>{wrong} not noticed</p>')
            st.markdown(f"**False alarms: {r['false_alarms_on_wearers'] + r['false_alarms_other']}**, of which {r['false_alarms_on_wearers']} on the "
                        f"{r['people_wearing']} people who wear one. Not noticed: {r['missed_called_wearing']} called \"wearing\", {r['missed_person_not_found']} not found.")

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
    st.title("Edge simulation")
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
        notice("camera", "Overloaded", f"At most {SAFETY_QUEUE} pictures wait. Older ones are skipped, so alerts stay up to date.", 2)
    else:
        notice("ok", "It keeps up with all cameras")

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
5. **Warn early.** If a person walks towards a running robot and would reach its zone within two seconds, a warning comes first.
6. **Alert once.** A problem must be seen in most pictures of one second. Then one alert starts, and it ends when the problem ends.

**Privacy.** Pictures are checked on the computer that runs this app and go to no other service. When you use the online version,
that computer is the web server. Uploads stay in memory and are not saved. Faces are blurred. There is no face recognition, no names and no worker scores.

**Limits.** The model learned from 700 photos, some of them computer-made. Feet and distance are judged from a flat picture.
It must be tested with photos from the real site before use.

**Credits.** Photos: Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://docs.ultralytics.com/datasets/detect/construction-ppe);
we cut out people and put them in new scenes. Model: fine-tuned from Ultralytics YOLO26 (AGPL-3.0). Hackday 2.0, problem IND04.
""")


st.set_page_config("ZoneGuard", str(ROOT / "static" / "icon.svg"), layout="wide")
st.logo(str(ROOT / "static" / "logo.svg"), size="large")
st.html(f"<style>{(ROOT / 'screens' / 'pages.css').read_text(encoding='utf-8')}</style>")
page = st.navigation({
    "": [st.Page(control_room, title="Control room", default=True), st.Page(live_gate, title="Gate check", url_path="gate"),
         st.Page(check_photo, title="Photo check", url_path="check"), st.Page(zones_page, title="Zones and rules", url_path="zones"),
         st.Page(history, title="Shift report", url_path="report"), st.Page(results_page, title="Test results", url_path="results"),
         st.Page(edge_page, title="Edge simulation", url_path="edge"), st.Page(about, title="How it works", url_path="about")]}, position="top")
page.run()
st.caption(f"{NOTE} Sample scenes are synthetic. Hackday 2.0, IND04.")
