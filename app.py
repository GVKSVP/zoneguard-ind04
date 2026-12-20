"""ZoneGuard screens. Start with: streamlit run app.py"""
import base64
import io
import json
import os
import tempfile
from dataclasses import replace
from html import escape
from pathlib import Path

import cv2
import numpy as np
import imageio_ffmpeg
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from detector import THRESHOLDS, Detector
from edge import SAFETY_QUEUE, data_per_day, most_cameras, simulate_queue
from monitor import CameraMonitor, blur_faces, camera_problem, draw, level_of, short_reasons
from report import NAME, place, priorities, report_html, seconds_ahead, seconds_of, unsafe_seconds
from rules import MIN_PERSON_HEIGHT, MISSING, SEVERITY, SEVERITY_NAME, UNCLEAR, UNKNOWN_ZONE, WEARING, WHOLE_PICTURE, Detection, Zone, check_scene
from tracker import STILL, camera_move
from video import COUNT_AFTER, number_people, people_at, steady_answer

ROOT = Path(__file__).parent
CAMERAS = {"camera1_walkway": "Conveyor hall", "camera2_assembly": "Machine hall", "camera3_robot": "Robot cell", "camera4_aisle": "Storage aisle"}
NUMBER = {name: i for i, name in enumerate(CAMERAS, 1)}
PHOTOS = {"Helmet in the hand": "photo_helmet_in_hand.jpg", "Head hidden behind a board": "photo_hidden_head.jpg"}
PHOTO_ZONE = Zone("Whole picture", WHOLE_PICTURE, ("helmet", "vest"))
GATE_ZONE = Zone("Gate", WHOLE_PICTURE, ("helmet", "vest"))
# Only on the control room page: the cameras fill the window, and the notes share one quiet line below them.
FULL_SCREEN = """<style>
.block-container { max-width: none; padding: 60px 0 0; }
.block-container > [data-testid="stVerticalBlock"] { gap: 0; }
.block-container [data-testid="stCaptionContainer"] { margin: 0; padding-left: 16px; }
.block-container [data-testid="stCaptionContainer"] p { max-width: none; margin: 0; font-size: 14px; line-height: 20px; padding: 5px 0; }
@media (min-width: 1001px) {
  .block-container > [data-testid="stVerticalBlock"] { display: grid; grid-template: "wall wall" 1fr "a b" auto / auto 1fr; height: calc(100dvh - 60px); min-height: 520px; }
  .st-key-wall { grid-area: wall; }
  .st-key-wall ~ * + * [data-testid="stCaptionContainer"] { padding-left: 8px; }
}
</style>"""
SHORT = {"robot": "In robot zone", "approach": "Near robot zone"}  # for the small cameras
CLIP_FPS, CLIP_SECONDS = 8, 14
SHIFT_START = pd.Timestamp("2026-12-19 14:05:00")  # pretend clock for the sample clips
MAX_SIDE = 1280          # pixels; larger uploads are made smaller
MAX_VIDEO_SECONDS = 10
VIDEO_FPS = 6            # about this many pictures per second are checked in an uploaded video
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
        st.session_state.zones["photo"] = [replace(PHOTO_ZONE)]  # a copy, because its rules can be changed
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
    """A sign plate with a message. Level 3 is red, 1 and 2 are yellow, 0 is grey. The sign "ok" is green."""
    look = "safe" if sign == "ok" else f"level{level}"
    more = f"<p>{escape(text)}</p>" if text else ""
    st.html(f'<div class="notice {look}"><img src="app/static/signs/{sign}.svg" alt=""><div><b>{escape(title)}</b>{more}</div></div>')


def table(headings, rows):
    """A plain table. A cell can be a text or (text, level)."""
    cell = lambda c: f'<td class="level{c[1]}">{escape(c[0])}' if isinstance(c, tuple) else f"<td>{escape(str(c))}"
    st.html('<div class="scroll"><table class="plain"><tr>' + "".join(f"<th>{escape(h)}" for h in headings)
            + "".join("<tr>" + "".join(map(cell, row)) for row in rows) + "</table></div>")


def gear_cell(kind, answer, wrong):
    """One piece of gear with its sign and its answer in words."""
    look, word = "bad" if wrong else "unsure" if answer == UNCLEAR else "", {WEARING: "on", MISSING: "missing"}.get(answer, UNCLEAR)
    return f'<span class="gear {look}"><img src="app/static/signs/{kind}.svg" alt=""><span>{kind.capitalize()}</span> <b>{word}</b></span>'


def people_list(rows, look=""):
    """One line per person: the number in the picture, the gear, and an optional remark."""
    st.html(f'<ol class="persons {look}">' + "".join(
        f'<li><b class="who"><span>Person </span>{number}</b>{gear}' + (f"<p>{escape(text)}</p>" if text else "") for number, gear, text in rows) + "</ol>")


def in_words(items):
    """["a", "b", "c"] becomes "a, b and c"."""
    items = [str(i) for i in items]
    return " and ".join(filter(None, [", ".join(items[:-1]), items[-1]]))


def how_many(number):
    return f"{number} {'person' if number == 1 else 'people'}"


def browser_part(name):
    """A part of a page that runs in the browser. Its files are in the folder `screens`."""
    files = {kind: (ROOT / "screens" / f"{name}.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js")}
    return st.components.v2.component(f"zoneguard_{name}", **files)


# ---------- screens ----------
def control_room():
    st.html(FULL_SCREEN)
    browser_part("control_room")(data={**wall_data(st.session_state.get("robot", True)), "press": st.session_state.get("robot_press")}, key="wall", height="stretch", on_robot_change=robot_switched)
    st.caption("Four simulated cameras. Recorded detections, live safety rules.")


def robot_switched():
    """Remember the switch for all pages. The number of the press goes back, so the screen knows the newest answer."""
    switch = st.session_state.wall.robot
    st.session_state.robot, st.session_state.robot_press = switch["running"], switch["press"]


def wall_data(robot):
    """Everything the control room shows. All safety decisions are already made here."""
    saved, cameras = json.loads((ROOT / "samples" / "clips.json").read_text()), []
    for name, place in CAMERAS.items():
        people, alerts = replay(name, robot)
        cameras.append({
            "number": NUMBER[name], "place": place, "horizon": saved[name]["horizon"],
            "zones": [{"name": z.name, "points": z.points, "robot": z.robot} for z in get_zones()[name]],
            "people": [[{"id": p.id, "box": [round(v) for v in p.box], "level": level_of(p), "why": ", ".join(short_reasons(p)).capitalize(),
                         "unclear": bool(p.unclear), "approach": any(kind == "approach" for kind, _ in p.problems)}
                        for p in frame] for frame in people],
            "alerts": [{"kind": a.kind, "text": NAME[a.kind], "short": SHORT.get(a.kind, NAME[a.kind]), "severity": a.severity, "who": a.who,
                        "start": a.start, "end": a.end, "ahead": seconds_ahead(alerts, a)} for a in alerts]})
    return {"cameras": cameras, "robot": robot, "fps": CLIP_FPS, "seconds": CLIP_SECONDS, "size": [960, 640],
            "start": 4, "clock_start": int(SHIFT_START.timestamp())}


def live_gate():
    st.title("Gate check")
    st.caption("Before you go in, the camera checks your helmet and your safety vest.")
    st.session_state.pop("gate", None)  # the camera is always off when this page opens
    live_check()
    get_detector()  # load the model now, so that the first answer comes fast


@st.fragment
def live_check():
    view, answer = st.columns([1.5, 1])
    with view:
        browser_part("gate")(data=st.session_state.get("gate"), key="gate_camera", on_photo_change=check_gate_photo, on_on_change=gate_switched)
    result = st.session_state.get("gate")
    people = result["people"] if result else None
    with answer.container(key="gate_answer"):
        if people is None:
            st.html('<div class="answers"><h2>You get one of three answers</h2>' + "".join(
                f'<p><img src="app/static/signs/{sign}.svg" alt=""><span><b>{title}</b>{text}</span></p>' for sign, title, text in (
                    ("ok", "Ready to go in", "Helmet and vest are on."), ("robot", "Stop", "Something is missing."),
                    ("check", "A person must check", "The camera cannot see enough."))) + "</div>")
        else:
            gate_plate(people)
            people_list([(i, "".join(gear_cell(kind, p[kind], p[kind] == MISSING) for kind in ("helmet", "vest")), "") for i, p in enumerate(people, 1)],
                        "one" if len(people) == 1 else "")
        needed = f"The model needed {result['ms']:.0f} ms for this picture on this computer. " if result else ""
        st.caption(f"{needed}No real gate is connected.")


def gate_plate(people):
    """The one big answer for everybody in view."""
    missing = [i for i, p in enumerate(people, 1) if MISSING in (p["helmet"], p["vest"])]
    unclear = [i for i, p in enumerate(people, 1) if UNCLEAR in (p["helmet"], p["vest"])]
    who = lambda numbers: f"Person {in_words(numbers)}: " if len(people) > 1 else ""
    if not people:
        if st.session_state.gate["gear"]:
            notice("check", "Step back", "The camera must see your whole body.", 1)
        else:
            notice("check", "Nobody in view", "Stand in front of the camera, with your whole body in the picture.")
    elif missing:
        gear = [name for kind, name in (("helmet", "helmet"), ("vest", "safety vest")) if any(p[kind] == MISSING for p in people)]
        notice("robot", "Stop", who(missing) + (f"Put on your {in_words(gear)}." if len(missing) == 1 else "Put on what is missing."), 3)
    elif unclear:
        notice("check", "A person must check", who(unclear) + "Step back and turn to the camera.", 2)
    else:
        notice("ok", "Ready to go in", "Helmet and vest are on.")


def gate_switched():
    st.session_state.pop("gate", None)


def check_gate_photo():
    """Judge the picture that the browser just sent."""
    photo = st.session_state.gate_camera.photo
    image = cv2.imdecode(np.frombuffer(base64.b64decode(photo["jpeg"]), np.uint8), cv2.IMREAD_COLOR)
    found, ms = get_detector().detect(image)
    people = check_scene(found, [GATE_ZONE], image.shape[1::-1], False)
    people.sort(key=lambda p: -p.box[2])  # from left to right on the screen, which shows the picture like a mirror
    state = lambda p: "PROBLEM" if MISSING in (p.helmet, p.vest) else "OK" if p.helmet == p.vest == WEARING else "CHECK"
    seen = [{"box": p.box, "helmet": p.helmet, "vest": p.vest, "state": state(p)} for p in people]
    ready, last = bool(seen) and all(p["state"] == "OK" for p in seen), st.session_state.get("gate") or {"ready": False, "people": None}
    if ready and not last["ready"]:
        seen = last["people"]  # one picture can miss somebody, so "ready" needs two pictures in a row
    st.session_state.gate = {"number": photo["number"], "size": image.shape[1::-1], "ms": ms, "ready": ready, "people": seen,
                             "gear": any(d.label != "forklift" for d in found)}  # gear without a person: somebody stands too close


def check_photo():
    st.title("Photo check")
    st.caption("The real model checks a photo or video now, on the computer that runs this app. "
               "Your file stays in memory, is never saved and goes to no other service.")
    choice = st.segmented_control("Choose a sample photo or check your own file", [*PHOTOS, "My own file"], default=next(iter(PHOTOS)), required=True)
    robot = st.session_state.get("robot", True)
    if choice != "My own file":
        photo_result(cv2.imread(str(ROOT / "samples" / PHOTOS[choice])), robot, choice)
        return

    with st.container(key="upload"):
        file = st.file_uploader(f"**Drop a photo or a short video here.** JPG or PNG photo, or MP4 video, up to 25 MB. Only the first {MAX_VIDEO_SECONDS} seconds of a video are checked.")
    if file is None:
        return
    kind = file.name.lower().rsplit(".", 1)[-1]
    if kind in ("jpg", "jpeg", "png"):
        image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            notice("check", "This photo cannot be read", "It may be damaged. Please try another one.")
        else:
            photo_result(shrink(image), robot, file.file_id)
    elif kind == "mp4":
        video_result(file.getvalue(), robot)
    else:
        notice("check", "This file type does not work here", "Please use a JPG or PNG photo, or an MP4 video.")


def shrink(image):
    scale = MAX_SIDE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def photo_result(image, robot, name):
    """Check one photo and show the answer. `name` tells photos apart, so that a new rule does not need the model again."""
    zones = get_zones()["photo"]
    left, right = st.columns([1.5, 1])
    picture, answer = left.empty(), right.empty()
    if st.session_state.get("photo", {}).get("name") != name:
        with picture:
            st.html(f'<div class="working" style="aspect-ratio: {image.shape[1]} / {image.shape[0]}"></div>')
        with answer.container():
            notice("camera", "Checking the photo", "The model is looking for people, helmets and vests.")
            found, ms = get_detector().detect(image)
        st.session_state.photo = {"name": name, "found": found, "ms": ms}
    result = st.session_state.photo
    people = sorted(check_scene(result["found"], zones, image.shape[1::-1], robot), key=lambda p: p.box[0])
    for number, person in enumerate(people, 1):
        person.id = number
    with picture.container():
        show(draw(image, people, zones, robot), "Faces are blurred automatically.")
    with answer.container():
        photo_plate(people, camera_problem(image))
        people_list([(p.id, "".join(gear_cell(kind, getattr(p, kind), kind in dict(p.problems)) for kind in ("helmet", "vest")), remark(p)) for p in people])
        st.caption(f"The model needed {result['ms']:.0f} ms for this picture on this computer.")
    with st.expander("Change the zones and rules for this photo"):
        blur_faces(image, people)
        zone_editor("photo", image)


def photo_plate(people, problem):
    """The answer for the whole photo and what to do now."""
    bad, check = [p for p in people if p.problems], [p for p in people if p.unclear and not p.problems]
    verb = lambda group: "has" if len(group) == 1 else "have"
    if not people:
        notice("camera" if problem else "check", "No people found",
               f"The {problem}, so this answer is not safe." if problem else "Try a photo that shows people and the floor they stand on.", int(bool(problem)))
    elif bad:
        worst = max((kind for p in bad for kind, _ in p.problems), key=SEVERITY.get)
        do = " ".join(map(advice, bad)) if len(bad) < 3 else f"Help person {in_words(p.id for p in bad)} now. The list shows what is wrong."
        notice(worst, f"{len(bad)} of {how_many(len(people))} {verb(bad)} a problem", do + (f" A person must also check person {in_words(p.id for p in check)}." if check else ""), SEVERITY[worst])
    elif check:
        notice("check", f"A person must check {len(check)} of {how_many(len(people))}", f"Look at person {in_words(p.id for p in check)}. The photo does not show enough to decide.", 1)
    elif problem:
        notice("camera", "This photo is hard to judge", f"The {problem}. Please take a new one.", 1)
    elif all(p.zone is None for p in people):
        notice("check", f"{how_many(len(people))}, all outside the zones", "No rule applies there. You can change the zones below.")
    else:
        notice("ok", f"No problem found for {how_many(len(people))}", "Everybody follows the rules of the zones.")


def advice(person):
    """What to do about the worst problem of one person."""
    kinds = dict(person.problems)
    if "robot" in kinds:
        return f"Person {person.id} must leave the robot zone."
    if "forklift" in kinds:
        return f"Person {person.id} must move away from the forklift."
    return f"Person {person.id} needs {in_words(f'a {kind}' for kind in ('helmet', 'vest') if kind in kinds)}."


def remark(person):
    """Where the person stands, other dangers, and why something is "can't tell"."""
    place = {PHOTO_ZONE.name: "", None: "Outside the zones", UNKNOWN_ZONE: "Zone: can't tell, the feet are hidden"}.get(person.zone, f"Zone: {person.zone}")
    dangers = [text for kind, text in person.problems if kind not in ("helmet", "vest")]
    if person.box[3] - person.box[1] < MIN_PERSON_HEIGHT:
        return "; ".join(filter(None, [place, *dangers, "too small in the picture to judge"])).capitalize() + "."
    hidden = [f"the {part} is hidden or not clear" for kind, part in (("helmet", "head"), ("vest", "upper body")) if getattr(person, kind) == UNCLEAR]
    return " ".join(t[0].upper() + t[1:] + "." for t in [place, *dangers, *hidden] if t)


def video_result(data, robot):
    zones, size = [PHOTO_ZONE], None
    bar = st.progress(0.0, "Checking the video…")
    checks, monitor, before = [], None, None
    rate, length, pictures = read_video(data, VIDEO_FPS)
    for second, frame in pictures:
        problem, size = camera_problem(frame), frame.shape[1::-1]
        monitor = monitor or CameraMonitor("Your video", zones, rate)
        found = [] if problem else get_detector().detect(frame)[0]
        move = camera_move(before, frame, [p.box for p in checks[-1][1]]) if checks else STILL
        people, _ = monitor.step(second, found, size, robot, problem, move)
        checks.append((second, people, [d.box for d in found if d.label in ("helmet", "no_helmet")]))
        before = frame
        bar.progress(min(second / length, 1.0), f"Checking second {int(second) + 1}…")
    if not checks:
        bar.empty()
        notice("check", "This video cannot be read", "Please try another MP4 file.")
        return
    paths, alerts = number_people(checks, monitor.log.alerts, rate)
    bar.progress(1.0, "Making the video with the boxes…")
    play_rate, _, pictures = read_video(data, 15)
    clip = encode_video((draw(frame, people_at(second, paths, alerts, 1 / rate), zones, robot, heads_near(second, checks, 1 / rate))
                         for second, frame in pictures), size, play_rate)
    bar.empty()

    left, right = st.columns([1.5, 1])
    with left:
        if clip:
            st.video(clip)
        else:
            notice("check", "The video was checked, but it cannot be shown here")
        st.caption("The faces of everyone who was found are blurred. The video is checked in memory and is not saved.")
    with right:
        bad = {a.who for a in alerts if a.kind != "camera"}
        for al in alerts:
            if al.kind not in ("helmet", "vest"):
                notice(al.kind, NAME[al.kind], ("From" if al.kind == "camera" else f"{al.who}, from") + f" second {al.start:.0f}", al.severity)
        counted = {n: path for n, path in paths.items() if isinstance(n, int)}
        answers = {n: {kind: steady_answer(n, kind, path, alerts) for kind in ("helmet", "vest")} for n, path in counted.items()}
        check = [n for n, a in answers.items() if UNCLEAR in a.values() and MISSING not in a.values()]
        if not counted and not alerts:
            notice("check", "No people counted", "Nobody was big enough and in view for long enough.")
        elif bad:
            worst = max((a.kind for a in alerts if a.kind != "camera"), key=SEVERITY.get)
            notice(worst, f"{len(bad)} of {how_many(len(counted))} {'has' if len(bad) == 1 else 'have'} a problem",
                   "The list shows what is wrong." + (f" A person must also check person {in_words(check)}." if check else ""), SEVERITY[worst])
        elif check:
            notice("check", f"A person must check {len(check)} of {how_many(len(counted))}", f"Look at person {in_words(check)}. The video does not show enough to decide.", 1)
        elif counted and not alerts:
            notice("ok", f"No problem found for {how_many(len(counted))}")
        rows = []
        for n, path in counted.items():
            rows.append((n, "".join(gear_cell(kind, a, a == MISSING) for kind, a in answers[n].items()), f"In view from second {path[0][0]:.1f} to {path[-1][0]:.1f}."))
        people_list(rows)
        st.caption(f"Checked {len(checks)} pictures from the first {checks[-1][0]:.0f} seconds. Each person is counted once. "
                   f"People who are very small or in view for less than {COUNT_AFTER} seconds get a box without a number and are not counted.")


def heads_near(second, checks, step):
    """Helmets and bare heads in the checks just before and after this second. All faces there are blurred."""
    return [box for at, _, heads in checks if abs(at - second) < step for box in heads]


def read_video(data, most_per_second):
    """Returns (pictures per second, seconds, [(second, picture), ...] one by one) for the start of a video. It is read from memory, not from disk."""
    video = cv2.VideoCapture(io.BytesIO(data), cv2.CAP_FFMPEG, [])
    fps = video.get(cv2.CAP_PROP_FPS) if video.isOpened() else 0
    step = max(round(fps / most_per_second), 1)

    def pictures():
        n = 0
        while fps > 0 and n < MAX_VIDEO_SECONDS * fps and video.grab():
            if n % step == 0:
                ok, frame = video.retrieve()
                if ok:
                    yield n / fps, shrink(frame)
            n += 1
    length = video.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else 0
    return fps / step, min(max(length, 1), MAX_VIDEO_SECONDS), pictures()


def encode_video(frames, size, fps):
    """H.264 bytes a browser can play. Made in a temporary file that is deleted at once; the upload is never saved."""
    width, height = size[0] // 2 * 2, size[1] // 2 * 2  # H.264 needs even sides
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
    zones, corners = get_zones()[key], st.session_state.setdefault(f"corners_{key}", [])
    left, right = st.columns([1.5, 1])
    with left.container(key=f"zone_picture_{key}"):
        height, width = image.shape[:2]
        st.html(f"<style>.st-key-zone_picture_{key} iframe {{ aspect-ratio: {width} / {height}; }}</style>")
        streamlit_image_coordinates(cv2.cvtColor(draw_corners(draw(image, [], zones, True), corners), cv2.COLOR_BGR2RGB), key=f"click_{key}",
                                    use_column_width="always", image_format="JPEG", jpeg_quality=88, cursor="crosshair", on_click=lambda: add_corner(key))
    with right.container(key=f"zone_rules_{key}"):
        st.caption("Tick what must be worn. In a robot zone, nobody may enter while the robot runs.")
        for i, zone in enumerate(zones):
            with st.container(key=f"zone_{key}_{i}", border=True, gap=None):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.html(f'<h3 class="zone">{escape(zone.name)}</h3>')
                    st.button("Delete", key=f"delete_{key}_{i}", on_click=delete_zone, args=(key, i))
                with st.container(horizontal=True, gap="medium"):
                    for rule, on in (("helmet", "helmet" in zone.needs), ("vest", "vest" in zone.needs), ("robot", zone.robot)):
                        widget = f"{rule}_{key}_{i}"
                        st.session_state[widget] = on  # the zone decides, also after "Delete" or a way back
                        st.checkbox({"helmet": "Helmet", "vest": "Vest", "robot": "Robot zone"}[rule], key=widget, on_change=set_rule, args=(zone, rule, widget))
        with st.container(key=f"new_zone_{key}", border=True, gap="small"):
            saved, missing = st.session_state.get(f"saved_{key}"), 3 - len(corners)
            if saved:
                notice("ok", f"{saved} is saved", "This photo is checked with it now." if key == "photo" else "The control room uses it now.")
            else:
                count = f"{len(corners)} corner{'s' * (len(corners) != 1)}. "
                step = (count if corners else "") + (f"Click {'at least ' + str(missing) + ' more' if corners else 'its corners'} on the floor in the picture."
                                                     if missing > 0 else "Click more corners, or save the zone.")
                st.html(f'<div class="step"><h3 class="zone">Draw a new zone</h3><p>{step}</p></div>')
            names = [z.name for z in zones]
            st.session_state.setdefault(f"name_{key}", next(f"Zone {n}" for n in range(len(zones) + 1, 999) if f"Zone {n}" not in names))
            title = st.text_input("Zone name", key=f"name_{key}", max_chars=20, persist_state="session").strip()
            wrong = not title or title in names
            if wrong:
                st.html("<p class=\"step\">Please give the new zone a name of its own.</p>")
            with st.container(horizontal=True):
                st.button("Save zone", key=f"save_{key}", type="primary", disabled=missing > 0 or wrong, on_click=save_zone, args=(key, title))
                st.button("Remove last corner", key=f"undo_{key}", disabled=not corners, on_click=corners.pop)
        st.button("Back to the original zones", key=f"reset_{key}", type="tertiary", on_click=reset_zones, args=(key,))


def draw_corners(picture, corners):
    """Show the new zone while it is drawn: white dots and lines with a dark edge."""
    height, width = picture.shape[:2]
    points, unit = [(int(x * width), int(y * height)) for x, y in corners], max(width, height) / 960
    for colour, extra in (((21, 18, 14), 4), ((255, 255, 255), 0)):
        if len(points) > 1:
            cv2.polylines(picture, [np.array(points)], len(points) > 2, colour, round((2 + extra) * unit), cv2.LINE_AA)
        for point in points:
            cv2.circle(picture, point, round((8 + extra / 2) * unit), colour, -1, cv2.LINE_AA)
    return picture


def add_corner(key):
    click = st.session_state[f"click_{key}"]
    st.session_state[f"corners_{key}"].append((click["x"] / click["width"], click["y"] / click["height"]))
    st.session_state.pop(f"saved_{key}", None)


def set_rule(zone, rule, widget):
    if rule == "robot":
        zone.robot = st.session_state[widget]
    else:
        zone.needs = tuple(kind for kind in ("helmet", "vest") if (st.session_state[widget] if kind == rule else kind in zone.needs))


def save_zone(key, title):
    get_zones()[key].append(Zone(title, list(st.session_state[f"corners_{key}"]), ("helmet",)))
    st.session_state[f"corners_{key}"].clear()
    st.session_state[f"saved_{key}"] = title
    st.session_state.pop(f"name_{key}", None)


def delete_zone(key, i):
    get_zones()[key].pop(i)
    st.session_state.pop(f"saved_{key}", None)


def reset_zones(key):
    """Back to the zones that the app starts with. Other cameras keep their changes."""
    mine = st.session_state.pop("zones")
    mine[key] = get_zones()[key]
    st.session_state.zones = mine
    st.session_state[f"corners_{key}"].clear()
    st.session_state.pop(f"saved_{key}", None)


def zones_page():
    st.title("Zones and rules")
    st.caption("Change a rule or draw a new zone. The control room uses it at once. Changes last until you close this page.")
    name = st.segmented_control("Camera", list(CAMERAS), default="camera3_robot", required=True, key="zones_camera", persist_state="session",
                                format_func=lambda n: f"{NUMBER[n]}  {CAMERAS[n]}", label_visibility="collapsed")
    image = cv2.imdecode(load_clip(name)[0][0], 1)
    blur_faces(image, replay(name, True)[0][0])
    zone_editor(name, image)


def history():
    title, action = st.columns([3, 1], vertical_alignment="bottom")
    title.title("Shift report")
    title.caption("Made from all alerts of the sample cameras. The clock is simulated. The printed report shows places, not people.")
    alerts = sorted((a for name in CAMERAS for a in replay(name, st.session_state.get("robot", True))[1]), key=lambda a: a.start)
    if not alerts:
        notice("ok", "No alerts", "Nothing happened with the current zones and rules.")
        return
    marks = st.session_state.setdefault("marks", {})
    mark = lambda a: marks.get(alert_key(a)) or "not checked"
    real = [a for a in alerts if mark(a) != "false alarm"]
    action.download_button("Download the report to print", report_html(alerts, CLIP_SECONDS, clock, NOTE, mark), "shift_report.html", "text/html",
                           type="primary", width="stretch", on_click="ignore")

    st.subheader("Fix these first")
    if not real:
        notice("ok", "Nothing to fix", "Every alert is marked as a false alarm.")
    st.html('<ol class="fixes">' + "".join(
        f'<li><div class="notice level{p["severity"]}"><img src="app/static/signs/{p["kind"]}.svg" alt=""><div><b>{p["what"]}</b><p>{escape(p["where"])}</p></div></div>'
        f'<b>{p["seconds"]:.1f} s<small>unsafe</small></b><p>{p["advice"]}</p></li>'
        for p in priorities(real, CLIP_SECONDS)) + "</ol>")

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.subheader("All alerts")
        with st.container(key="alerts", gap=None):
            for a in alerts:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.html(f'<div class="alert"><img src="app/static/signs/{a.kind}.svg" alt=""><div><b>{NAME[a.kind]}</b><p>{escape(place(a))}{"" if a.kind == "camera" else ", " + a.who}</p></div>'
                            f'<div>{SEVERITY_NAME[a.severity].capitalize()}<p>{clock(a.start)}, {seconds_of(a, CLIP_SECONDS):.1f} s</p></div></div>')
                    st.segmented_control(f"{NAME[a.kind]}, {clock(a.start)}", ["correct", "false alarm"], default=marks.get(alert_key(a)), key=f"mark {alert_key(a)}",
                                         format_func=str.capitalize, label_visibility="collapsed", on_change=keep_mark, args=(alert_key(a),))
        rows = pd.DataFrame([{
            "Time": clock(a.start), "Severity": SEVERITY_NAME[a.severity].capitalize(), "What": a.text, "Who": a.who, "Zone": a.zone,
            "Camera": a.camera, "Seconds": round(seconds_of(a, CLIP_SECONDS), 1), "Supervisor": mark(a)} for a in alerts])
        st.download_button("Download as CSV", rows.to_csv(index=False).encode("utf-8-sig"), "alerts.csv", "text/csv", on_click="ignore")
    with right:
        checked = sum(mark(a) != "not checked" for a in alerts)
        wrong = len(alerts) - len(real)
        if checked == len(alerts):
            notice("ok", f"All {checked} alerts are checked", f"{checked - wrong} correct, {wrong} false alarm{'s' * (wrong != 1)}. False alarms are not counted in this report.")
        else:
            notice("check", f"{checked} of {len(alerts)} alerts are checked", "Was each alert correct? False alarms are not counted in this report.")
        st.subheader("Unsafe seconds per zone")
        zones = unsafe_seconds(real, CLIP_SECONDS, place)
        st.html('<div class="bars">' + "".join(f'<p>{escape(zone)}<b>{s:.1f} s</b></p><i style="width:{100 * s / max(zones.values()):.1f}%"></i>' for zone, s in zones.items()) + "</div>")
        st.caption("Alerts at the same time are added together.")


def alert_key(alert):
    return alert.camera, alert.who, alert.kind, alert.start


def keep_mark(key):
    """Remember what the supervisor pressed, also when the page is changed."""
    st.session_state.marks[key] = st.session_state[f"mark {key}"]


def results_page():
    st.title("Test results")
    test = load_results("test")
    if not test:
        st.info("The test has not been run yet.")
        return
    st.caption(f"Measured once on {test['photos']} photos that the model never saw during training. One square is one person.")
    for column, kind in zip(st.columns(2, gap="large"), ("helmet", "vest")):
        r = test["violations"][kind]
        groups = [("caught", r["caught"], "caught", ""), ("unsure", r["missed_cant_tell"], "can't tell", "sent to a person"),
                  ("missed", r["missed_called_wearing"] + r["missed_person_not_found"], "not noticed",
                   f"{r['missed_called_wearing']} called \"wearing\", {r['missed_person_not_found']} not found"),
                  ("wrong", r["false_alarms_on_wearers"] + r["false_alarms_other"], "false alarms", f"{r['false_alarms_on_wearers']} of them on the {r['people_wearing']} people who wear one")]
        column.html(f'<div class="score"><img src="app/static/signs/{kind}.svg" alt=""><div><b>{r["caught"]} of {r["people_without"]}</b><p>people without a {kind} were caught</p></div><div><b>{groups[3][1]}</b><p>false alarms</p></div></div>'
                    '<div class="people">' + "".join(f'<p><b>{count}</b> {name}<small>{more}</small></p><div class="{look}">{"<i></i>" * count}</div>' for look, count, name, more in groups) + "</div>")

    mistakes = load_results("mistakes/chosen")
    if mistakes:
        st.subheader("Real mistakes")
        st.html('<div class="mistakes">' + "".join(
            f'<figure><img src="{data_uri((ROOT / "results" / "mistakes" / m["file"]).read_bytes())}" alt=""><figcaption><b>{"False alarm" if m["truth"] == WEARING else "Not noticed"}</b>'
            f'<p>{m["gear"].capitalize()} {"on" if m["truth"] == WEARING else "missing"}. The model said: {m["model"]}. {escape(m["reason"])}</p></figcaption></figure>' for m in mistakes) + "</div>")

    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.subheader("Where it gets harder")
        table(["Situation", "No helmet: caught", "No vest: caught", "False alarms"], [
            [title[0].upper() + title[1:], *(f"{h[k]['caught']} of {h[k]['people_without']}" for k in ("helmet", "vest")),
             sum(h[k]["false_alarms_on_wearers"] + h[k]["false_alarms_other"] for k in h)]
            for title, h in {f"all {test['photos']} photos as they are": test["violations"], **test["hard"]}.items()])
        st.caption("Dark and blurred versions were made from the same test photos.")
    clips = load_results("clips")
    if clips:
        with right:
            st.subheader("Video alerts against the answer key")
            events = [e for c in clips["clips"].values() for e in c["events"]]
            st.html(f'<p class="lead"><b>{clips["caught"]} of {clips["events"]}</b> planned events raised an alert. <b>{clips["repeated_alerts"]}</b> repeated alerts, <b>{clips["false_alerts"]}</b> false alerts.</p>'
                    '<div class="events">' + "".join(f'<p><img src="app/static/signs/{e["kind"]}.svg" alt="{NAME[e["kind"]]}">{e["seconds_until_alert"]:.1f} s</p>' for e in events) + "</div>")
            st.caption("Seconds until each alert started. Four short synthetic clips made by us. This shows that the alert logic works; it is too small to prove accuracy.")

    left, right = st.columns([1.4, 1], gap="large")
    speed = {name: load_results(f"latency_{place}") for name, place in (("Processor", "cpu"), ("Graphics card", "gpu"))}
    speed = {name: r for name, r in speed.items() if r}
    if speed:
        with left:
            st.subheader("Speed for one picture, in milliseconds")
            table(["Step", *(h for name in speed for h in (f"{name}, typical", "slow case"))],
                  [[step.capitalize(), *(f"{r['ppe'][step][k]:.1f}" for r in speed.values() for k in ("median_ms", "p95_ms"))] for step in ("loading", "detection", "rules", "drawing", "total")])
            st.caption(f"Typical is the median, slow case is the 95th percentile. Measured on a laptop ({', '.join(r['hardware'] for r in speed.values())}). This is a simulation, not the speed of a small edge device.")
    with right:
        st.subheader("Scores for each thing the model looks for")
        table(["Looks for", "Precision", "Recall", "mAP50", "Examples"],
              [[name.replace("_", " ").capitalize(), *(f"{c[k]:.1%}" for k in ("precision", "recall", "ap50")), c["boxes"]] for name, c in test["per_class"].items()])
        st.caption(f"Mean mAP50: {test['map50']:.1%}. Precision: how often a find is right. Recall: how much of the real things is found.")


def data_uri(jpeg):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def edge_page():
    st.title("Edge simulation")
    st.caption("A simulation. The speed was measured on our laptop, which is not an edge device. The other values are assumptions that you can change.")

    st.subheader("How many cameras can one computer handle?")
    controls, answer = st.columns([1, 1.9], gap="large")
    with controls:
        cameras = st.slider("Cameras", 1, 64, 3)
        fps = st.slider("Pictures per second from each camera", 1, 15, 2)
        place = st.segmented_control("Computer", ["cpu", "gpu"], default="cpu", format_func={"cpu": "Laptop processor", "gpu": "Laptop graphics card"}.get, required=True)
        model = st.segmented_control("Model", ["ppe", "ppe_n"], default="ppe", format_func={"ppe": "Accurate (used here)", "ppe_n": "Fast"}.get, required=True)
        slower = st.slider("How many times slower than this laptop is the edge device?", 1, 10, 1, help="Our assumption. Measure a real device before buying it.")
    latency, choice = load_results(f"latency_{place}"), load_results("model_choice")
    ms = latency[model]["total"]["median_ms"] * slower
    v = choice["ppe_s960" if model == "ppe" else "ppe_n"]["violations"]
    most, load = most_cameras(fps, ms), cameras * fps * ms / 1000
    r = simulate_queue(cameras, fps, ms, seconds=max(60, 6000 // (cameras * fps)))  # long enough to see a queue that grows slowly
    wanted = f"{cameras} camera{'s' * (cameras > 1)}"
    limit = f"This computer can handle at most {most} at this speed." if most else "This computer is too slow for one camera at this speed."
    with answer:
        if cameras <= most:
            notice("ok", f"It keeps up with {wanted}", limit)
        else:
            notice("camera", f"Overloaded with {wanted}", f"{limit} At most {SAFETY_QUEUE} pictures wait. Older ones are skipped, so the wait does not keep growing.", 2)
        scale = 100 / max(load, 1)  # per cent of the width for one second of work
        st.html(f'<div class="load" style="--limit:{scale:.2f}%"><div style="width:{load * scale:.2f}%">'
                + "".join(f'<i class="{"fits" if n <= most else "over"}">{n if cameras <= 16 else ""}</i>' for n in range(1, cameras + 1)) + "</div></div>"
                f'<p class="key">One block is the work for one camera. The line is the most that this computer can do. Now it is {min(100 * load, 100):.0f} % busy.</p>')
        a, b = st.columns(2)
        a.metric("Pictures skipped", f"{r['dropped_percent']:.0f} %")
        b.metric("Typical wait for a result", f"{r['delay_ms']:.0f} ms")
        st.caption(f"This model needs {latency[model]['total']['median_ms']:.0f} ms per picture on {latency['hardware']}. On the validation photos it caught "
                   f"{v['helmet']['caught']} of {v['helmet']['people_without']} people without a helmet and {v['vest']['caught']} of {v['vest']['people_without']} without a vest.")

    st.subheader("How much data leaves the factory each day?")
    controls, answer = st.columns([1, 1.9], gap="large")
    with controls:
        mbps = st.slider("Video stream per camera (megabits per second, assumption)", 1, 8, 4)
        per_camera = st.slider("Alerts per camera per day (assumption)", 10, 1000, 100, step=10)
    example = json.dumps({"what": "no helmet", "who": "Person 2", "zone": "Assembly", "camera": "Camera 2", "start": "14:05:12", "end": "14:05:20", "severity": "HIGH"})
    video, alerts = data_per_day(cameras, mbps, per_camera, len(example))
    seconds = 86400 * alerts / (video * 1000)
    with answer:
        st.html(f'<div class="day"><p><b>{video:,.0f} GB</b> If full video went to the cloud. The internet line is busy for 24 hours.</p><i style="width:100%"></i>'
                f'<p><b>{alerts:.2g} MB</b> With ZoneGuard, text alerts only. The same line is busy for {seconds:.2g} seconds.</p><i style="width:1px"></i></div>')
        st.caption("Both bars have the same scale. The second one would be too thin to see, so it is drawn one pixel wide.")
        st.html(f'<p class="example">One alert as it would be sent:<br>{escape(example)}</p>')


def about():
    st.title("How it works")
    st.html('<p class="lead">The model only finds people and gear. Plain rules, which anybody can read, decide who needs help.</p>')
    shots = story()
    steps = [
        ("Find", "AI model", "A small AI model finds people, helmets, vests, bare heads, bodies without a vest, and forklifts."),
        ("Link", "Plain rule", "Each item goes to the right person. A helmet counts only on the head, not in the hand."),
        ("Be honest", "Plain rule", 'Each answer is wearing, missing or can\'t tell. "Can\'t tell" goes to a person.'),
        ("Place", "Plain rule", "The point where the feet touch the floor decides the zone. Each zone has its own rules."),
        ("Warn early", "Plain rule", "If a person would walk into the zone of a running robot within two seconds, the warning comes first."),
        ("Alert once", "Plain rule", "A problem must be seen in most pictures of one second. Then one alert starts. It ends when the problem ends.")]
    st.html('<ol class="story">' + "".join(f'<li>{shot}<h3>{n} {name}<small>{who}</small></h3><p>{text}</p></li>' for n, (shot, (name, who, text)) in enumerate(zip(shots, steps), 1)) + "</ol>")
    a, b = st.columns(2, gap="large")
    a.markdown("""### What makes it different
The zone and the machine decide, not only the helmet. The same person is safe next to a stopped robot and in danger next to a running one.
It says "can't tell" instead of guessing. It warns before the danger, not after.""")
    b.markdown("""### Privacy
Pictures are checked on the computer that runs this app and go to no other service. When you use the online version, that computer is the web server.
Uploads stay in memory and are not saved. Faces are blurred. There is no face recognition, no names and no worker scores.""")
    a.markdown(f"""### Limits
The model learned from {load_results("dataset")["images"]["train"]} photos, some of them computer-made. Feet and distance are judged from a flat picture.
It must be tested with photos from the real site before use.""")
    b.markdown("""### Credits
Photos: Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://docs.ultralytics.com/datasets/detect/construction-ppe);
we cut out people and put them in new scenes. Model: fine-tuned from Ultralytics YOLO26 (AGPL-3.0). Hackday 2.0, problem IND04.""")


@st.cache_data(show_spinner="Making the pictures…")
def story():
    """The six pictures for "How it works" as HTML, made with the real model, the real rules and a sample camera."""
    size, floor, shots = (960, 640), [Zone("Floor", [(0.02, 0.45), (0.98, 0.45), (0.98, 0.98), (0.02, 0.98)], ("helmet",))], []
    for file in ("photo_helmet_in_hand.jpg", "photo_hidden_head.jpg"):
        image = cv2.imread(str(ROOT / "samples" / file))
        found = get_detector().detect(image)[0]
        people = check_scene(found, floor, size, False)
        worst = next(p for p in people if p.helmet != WEARING)
        if not shots:
            plain = image.copy()
            blur_faces(plain, people)
            names = {"no_helmet": "bare head", "no_vest": "no vest"}
            shots.append(shot(plain, (190, 150), [(names.get(d.label, d.label), d.box) for d in found]))
        for number, person in enumerate(people, 1):
            person.id = number
        head = worst.box[1] + 0.35 * (worst.box[3] - worst.box[1])
        in_hand = [("not on the head", d.box) for d in found if d.label == "helmet" and d.box[1] > head]
        shots.append(shot(draw(image, people, [], False), ((worst.box[0] + worst.box[2]) / 2 - 240, worst.box[1] - 40), in_hand, "helmet" if in_hand else "check"))

    saved = json.loads((ROOT / "samples" / "clips.json").read_text())
    name = next(n for n in CAMERAS if any(z["robot"] for z in saved[n]["zones"]))
    zones, (frames, found, problems) = [Zone(**z) for z in saved[name]["zones"]], load_clip(name)
    monitor = CameraMonitor(name, zones, CLIP_FPS)
    people = [monitor.step(n / CLIP_FPS, f, size, True, p)[0] for n, (f, p) in enumerate(zip(found, problems))]
    start = {a.kind: a for a in monitor.log.alerts}
    feet = lambda n: next((round((p.box[0] + p.box[2]) / 2), round(p.box[3])) for p in people[n] if f"Person {p.id}" == start["robot"].who)
    for moment in (start["approach"].start - 0.75, start["approach"].start + 1, start["robot"].start + 1):
        n = round(moment * CLIP_FPS)
        picture, (x, y) = draw(cv2.imdecode(frames[n], 1), people[n], zones, True), feet(n)
        if len(shots) == 3:
            corner = x - 70, y - 314
        if len(shots) == 4:
            past = feet(n - CLIP_FPS)
            cv2.arrowedLine(picture, (x, y), (x + 2 * (x - past[0]), y + 2 * (y - past[1])), (30, 194, 255), 5, cv2.LINE_AA, tipLength=0.2)
        cv2.circle(picture, (x, y), 8, (255, 255, 255), -1, cv2.LINE_AA)
        shots.append(shot(picture, corner, sign=["", "approach", "robot"][len(shots) - 3]))
    return shots


def shot(image, corner, marks=(), sign="", width=480):
    """A 4:3 part of a picture. The marks are (text, box) and are drawn by the browser, so that they stay sharp."""
    height = width * 3 // 4
    x, y = min(max(int(corner[0]), 0), image.shape[1] - width), min(max(int(corner[1]), 0), image.shape[0] - height)
    frames = "".join(f'<i class="{text}" style="left:{100 * (x1 - x) / width:.1f}%;top:{100 * (y1 - y) / height:.1f}%;width:{100 * (x2 - x1) / width:.1f}%;height:{100 * (min(y2, y + height - 3) - y1) / height:.1f}%">'
                     f'<b>{escape(text)}</b></i>' for text, (x1, y1, x2, y2) in marks)
    return f'<div class="shot"><img src="{data_uri(cv2.imencode(".jpg", image[y:y + height, x:x + width])[1])}" alt="">{frames}{sign and f'<img class="sign" src="app/static/signs/{sign}.svg" alt="">'}</div>'


st.set_page_config("ZoneGuard", str(ROOT / "static" / "icon.svg"), layout="wide")
st.logo(str(ROOT / "static" / "logo.svg"), size="large")
st.html(f"<style>{(ROOT / 'screens' / 'pages.css').read_text(encoding='utf-8')}</style>")
page = st.navigation({
    "": [st.Page(control_room, title="Control room", default=True), st.Page(live_gate, title="Gate check", url_path="gate"),
         st.Page(check_photo, title="Photo check", url_path="check"), st.Page(zones_page, title="Zones and rules", url_path="zones"),
         st.Page(history, title="Shift report", url_path="report"), st.Page(results_page, title="Test results", url_path="results"),
         st.Page(edge_page, title="Edge simulation", url_path="edge"), st.Page(about, title="How it works", url_path="about")]}, position="top")
# On a phone the menu lies over the page, so it closes as soon as a new page opens.
with st.container(key="close_menu"):
    st.html(f"<script>/* {page.title} */ if (innerWidth < 768) document.querySelector('[data-testid=stSidebarCollapseButton] button')?.click()</script>",
            unsafe_allow_javascript=True)
page.run()
st.caption(f"{NOTE} Sample scenes are synthetic. Hackday 2.0, IND04.")
