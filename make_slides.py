"""Build the 7 slides. Run:  python make_slides.py   ->  docs/ZoneGuard_IND04.pptx

Measured numbers are never typed here. They come from the results folder, and a missing number
shows as "pending". Pictures come from samples and docs/screenshots. Run this file again after
every new measurement or screenshot. (Changes made by hand in PowerPoint are overwritten.)
"""
import json
from pathlib import Path

import cv2
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from edge import data_per_day, most_cameras
from monitor import blur_faces
from rules import Person

TEAM = "[Team name]"
MEMBERS = "[Member names]"

OUT = Path("docs/ZoneGuard_IND04.pptx")
SHOTS = Path("docs/screenshots")
PENDING = "pending"

BACK, PANEL, LINE = "0E191E", "1B2B32", "48616B"
WHITE, GREY = "F2F6F7", "B4C5CB"
AMBER, GREEN, RED = "F6B93B", "5BD197", "FF8080"
DARK = "0E191E"  # text on a bright shape


# ---------- numbers ----------

def read(name, *keys):
    """One value from results/<name>.json, or None when the file or the key is missing."""
    path = Path(f"results/{name}.json")
    value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def show(value, pattern="{}"):
    return PENDING if value is None else pattern.format(value)


def add(*values):
    return None if None in values else sum(values)


def violation_row(gear):
    """People without this gear, caught, missed, can't tell, false alarms (unseen test photos)."""
    v = lambda key: read("test", "violations", gear, key)
    return [v("people_without"), v("caught"),
            add(v("missed_called_wearing"), v("missed_person_not_found")), v("missed_cant_tell"),
            add(v("false_alarms_on_wearers"), v("false_alarms_other"))]


def speed(chip):
    """Milliseconds for one picture, all steps: (usual time, time that 95% stay under)."""
    total = read(f"latency_{chip}", "ppe", "total") or {}
    return [show(total.get(key), "{:.0f} ms") for key in ("median_ms", "p95_ms")]


def hardware(chip):
    """Name of the measured chip, without the marks that only make it longer."""
    name = show(read(f"latency_{chip}", "hardware"))
    for extra in ("(R)", "(TM)", " Processor", " GeForce", " GPU"):
        name = name.replace(extra, "")
    return name


def hardest_conditions(count=3):
    """The conditions where the smallest share of people without gear was caught."""
    rows = []
    for title, gear in (read("test", "hard") or {}).items():
        people = sum(g["people_without"] for g in gear.values())
        caught = sum(g["caught"] for g in gear.values())
        alarms = sum(g["false_alarms_on_wearers"] + g["false_alarms_other"] for g in gear.values())
        if people:
            rows.append((caught / people, title.split(" (")[0].capitalize(), f"{caught} of {people}", str(alarms)))
    return [row[1:] for row in sorted(rows)[:count]] or [(PENDING, PENDING, PENDING)]


# ---------- drawing helpers (all positions are inches) ----------

def colour(hex_code):
    return RGBColor.from_string(hex_code)


def write(frame, lines, size, color, bold, align):
    """Fill a text frame. A line is a text, or (text, size, colour, bold)."""
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        text, s, c, b = line if isinstance(line, tuple) else (line, size, color, bold)
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(3)
        run = paragraph.add_run()
        run.text = text
        run.font.size, run.font.bold, run.font.color.rgb = Pt(s), b, colour(c)


def text(slide, x, y, w, h, lines, size=18, color=WHITE, bold=False, align=PP_ALIGN.LEFT, middle=False):
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE if middle else MSO_ANCHOR.TOP
    write(frame, lines, size, color, bold, align)


def box(slide, x, y, w, h, lines="", fill=PANEL, size=18, color=WHITE, bold=True,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, outline=None, align=PP_ALIGN.CENTER):
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    item.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        item.adjustments[0] = min(0.1 / min(w, h), 0.5)
    if shape == MSO_SHAPE.PENTAGON:
        item.adjustments[0] = 0.2
    if fill:
        item.fill.solid()
        item.fill.fore_color.rgb = colour(fill)
    else:
        item.fill.background()
    if outline:
        item.line.color.rgb, item.line.width = colour(outline), Pt(1.5)
    else:
        item.line.fill.background()
    frame = item.text_frame
    frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.2 if align == PP_ALIGN.LEFT else 0.1)
    frame.margin_right = Inches(0.1)
    if lines:
        write(frame, lines, size, color, bold, align)
    return item


def picture(slide, path, x, y, w, h, description, fill_frame=False):
    """Show a real picture, or a plainly marked empty frame when the file does not exist yet."""
    if not Path(path).exists():
        frame = box(slide, x, y, w, h, [("SCREENSHOT PENDING", 20, AMBER, True), (Path(path).as_posix(), 14, GREY, False)],
                    outline=AMBER)
        frame.line.dash_style = MSO_LINE.DASH
        return
    with Image.open(path) as image:
        ratio = image.width / image.height
    if fill_frame:  # cut off what does not fit
        item = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
        if ratio > w / h:
            item.crop_left = item.crop_right = (1 - w / h / ratio) / 2
        else:
            item.crop_top = item.crop_bottom = (1 - ratio / (w / h)) / 2
    else:  # show the whole picture, centred in the frame
        new_w, new_h = min(w, h * ratio), min(h, w / ratio)
        item = slide.shapes.add_picture(str(path), Inches(x + (w - new_w) / 2), Inches(y + (h - new_h) / 2),
                                        Inches(new_w), Inches(new_h))
    item._element.nvPicPr.cNvPr.set("descr", description)


def table(slide, x, y, widths, row_height, rows, colours=None, size=16):
    """First row = headings. `colours` gives one text colour per column."""
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)),
                                   Inches(row_height * len(rows)))
    grid = shape.table
    grid.horz_banding = False
    for c, width in enumerate(widths):
        grid.columns[c].width = Inches(width)
    for r, row in enumerate(rows):
        grid.rows[r].height = Inches(row_height)
        for c, value in enumerate(row):
            cell = grid.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = colour(LINE if r == 0 else PANEL)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            color = WHITE if r == 0 or not colours else colours[c]
            write(cell.text_frame, str(value), 14 if r == 0 else size, color, r == 0 or c > 0,
                  PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)
            cell.text_frame.paragraphs[0].space_after = Pt(0)


def new_deck():
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    master = deck.slide_master
    master.background.fill.solid()
    master.background.fill.fore_color.rgb = colour(BACK)
    # Light text is the default, so text that is added later in PowerPoint is readable too.
    for name, value in {"bg1": "dk1", "tx1": "lt1", "bg2": "dk2", "tx2": "lt2"}.items():
        master._element.find(qn("p:clrMap")).set(name, value)
    title = deck.slide_layouts[5].placeholders[0]
    title.left, title.top, title.width, title.height = Inches(0.6), Inches(0.75), Inches(12.1), Inches(0.8)
    return deck


def new_slide(deck, number, label, headline, notes):
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    title = slide.shapes.title.text_frame
    title.word_wrap, title.vertical_anchor = True, MSO_ANCHOR.TOP
    title.margin_left = title.margin_right = title.margin_top = title.margin_bottom = 0
    write(title, headline, 34, WHITE, True, PP_ALIGN.LEFT)
    text(slide, 0.6, 0.38, 8, 0.32, f"{number}  {label}", 16, AMBER, True)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def source(slide, line, width=12.1):
    text(slide, 0.6, 7.0, width, 0.25, line, 11, GREY)


# ---------- the 7 slides ----------

def slide_1(deck):
    slide = new_slide(deck, 1, "Problem Statement", "A helmet in the picture is not always on a head",
        "This is problem IND04: checking safety gear in real time, close to the camera. "
        "In 2023, registered factories in India reported 1,090 deaths, from many causes, not only missing gear. "
        "The worker on the left has a helmet, but only in the hand. "
        "A simple detector sees a helmet and may think that all is well. "
        "This photo is a test scene that we built.")
    title = slide.shapes.title
    title.left, title.top, title.width, title.height = Inches(0.6), Inches(0.75), Inches(5.6), Inches(1.3)
    photo = cv2.imread("samples/photo_helmet_in_hand.jpg")
    blur_faces(photo, [Person((232, 184, 423, 592)), Person((506, 208, 616, 542))])
    cv2.imwrite(str(SHOTS / "helmet_in_hand.jpg"), photo)
    picture(slide, SHOTS / "helmet_in_hand.jpg", 6.6, 0, 6.733, 7.5,
            "Warehouse test scene: one worker carries a helmet in the hand, another wears helmet and vest", True)
    # These marks explain the problem. They are drawn by us and are not model output.
    box(slide, 6.72, 4.2, 1.28, 1.0, fill=None, outline=RED, shape=MSO_SHAPE.OVAL)
    box(slide, 6.85, 5.3, 1.9, 0.45, "In the hand", RED, 16, DARK)
    box(slide, 10.5, 1.75, 1.9, 0.45, "On the head", GREEN, 16, DARK)

    text(slide, 0.6, 2.2, 2.2, 0.9, "1,090", 54, AMBER, True, middle=True)
    text(slide, 2.85, 2.2, 3.3, 0.9, ["deaths reported by India's", "registered factories in 2023*"], 18, WHITE, middle=True)
    text(slide, 0.6, 3.3, 5.5, 0.8, ["Nobody can watch every camera all shift long.", "Counting helmets does not show who is safe."], 18, GREY)
    box(slide, 0.6, 4.3, 5.5, 1.05, [("IND04", 24, AMBER, True),
        ("Edge-Computed Computer Vision for Real-Time PPE Compliance", 14, WHITE, False)], align=PP_ALIGN.LEFT)
    box(slide, 0.6, 5.5, 5.5, 1.15, [(TEAM, 24, WHITE, True), (MEMBERS, 18, GREY, False)],
        fill=None, outline=LINE, align=PP_ALIGN.LEFT)
    text(slide, 0.6, 6.75, 5.8, 0.6, [
        "*All causes; some states sent no data. Source: DGFASLI, Reference Note 2024, Table 8(c).",
        "Photo: test scene made by us from Ultralytics Construction-PPE images (CC BY 4.0)."], 11, GREY)


def slide_2(deck):
    slide = new_slide(deck, 2, "Proposed Solution", "ZoneGuard asks: who, where, and are we sure?",
        "ZoneGuard links each helmet and vest to the right person. "
        "It answers wearing, missing, or can't tell, so it does not guess when a head is hidden. "
        "Each zone has its own rule, and the robot zone is only closed while the robot runs. "
        "One problem gives one steady alert, and a blind camera is an alert too. "
        "It is a prototype that helps a supervisor, and it does not replace safety equipment, machine guards or trained staff.")
    picture(slide, SHOTS / "photo_check.png", 0.6, 1.75, 6.9, 3.55, "ZoneGuard checks a photo and explains its answer")
    answers = [("✓", "Wearing", "gear is on this person", GREEN), ("✕", "Missing", "gear is not worn", RED),
               ("?", "Can't tell", "a human should look", AMBER)]
    for i, (sign, word, meaning, color) in enumerate(answers):
        y = 1.75 + i * 1.22
        box(slide, 7.9, y, 4.8, 1.1)
        box(slide, 8.1, y + 0.2, 0.7, 0.7, sign, color, 24, DARK, shape=MSO_SHAPE.OVAL)
        text(slide, 9.05, y + 0.14, 3.5, 0.85, [(word, 24, color, True), (meaning, 16, GREY, False)], middle=True)
    rules = [("Rules per zone", "helmet, vest, or both"), ("Robot zone", "closed while the robot runs"),
             ("One alert per event", "no flicker, no flood"), ("Blind camera", "is an alert, not “all safe”")]
    for i, (word, meaning) in enumerate(rules):
        text(slide, 0.6 + i * 3.1, 5.6, 2.8, 0.95, [(word, 20, WHITE, True), (meaning, 16, GREY, False)])
    text(slide, 0.6, 6.75, 12.1, 0.35, "Prototype: it helps a supervisor. It does not replace safety equipment, machine guards or trained staff.", 16, AMBER)


def slide_3(deck):
    slide = new_slide(deck, 3, "Target Users", "Made for the supervisor who has to act",
        "Our main user is the shift supervisor. They need to know who, where and what, in one line. "
        "The safety manager uses the alert history to see which zones need attention. "
        "The IT team likes that the detection runs on a local machine. "
        "Workers matter too: we do not recognise faces, and the app can blur the face area.")
    picture(slide, SHOTS / "control_room.png", 0.6, 1.75, 7.1, 4.9, "The ZoneGuard control room with camera pictures and alerts")
    box(slide, 8.0, 1.75, 4.73, 1.7, [("Shift supervisor", 24, DARK, True), ("“Who, where, what is wrong?”", 18, DARK, False),
        ("Gets one clear alert and acts", 18, DARK, False)], AMBER, align=PP_ALIGN.LEFT)
    others = [("Safety manager", "Sees which zones need attention"), ("Plant IT", "Detection stays on a local machine"),
              ("Workers", "No face recognition")]
    for i, (who, gain) in enumerate(others):
        box(slide, 8.0, 3.6 + i * 1.04, 4.73, 0.94, [(who, 20, WHITE, True), (gain, 16, GREY, False)], align=PP_ALIGN.LEFT)
    source(slide, "User needs are our own assumptions. We have not interviewed users yet.")


def slide_4(deck):
    photos = read("test", "photos")
    slide = new_slide(deck, 4, "Technical Approach", "Five small steps, all on the local machine",
        "The picture goes through five steps, and a small YOLO model with ONNX does the detection. "
        "The other steps are plain code that we can read and test. "
        "Only the text alert needs to leave the machine. "
        f"The table uses {show(photos)} test photos that the model never saw, and it shows misses and false alarms too. "
        "The speed is a laptop simulation, not a real edge device.")
    box(slide, 0.6, 1.7, 10.3, 2.05, fill=None, outline=LINE)
    text(slide, 0.8, 1.78, 6, 0.3, "LOCAL MACHINE", 14, GREY, True)
    steps = [("Camera", "picture"), ("Detect", "YOLO + ONNX"), ("Link gear", "to a person"), ("Zone rules", "plain code"),
             ("Steady alert", "one per event")]
    for i, (word, detail) in enumerate(steps):
        box(slide, 0.8 + i * 1.99, 2.2, 1.91, 1.35, [(word, 20, WHITE, True), (detail, 14, GREY, False)],
            shape=MSO_SHAPE.PENTAGON if i < 4 else MSO_SHAPE.ROUNDED_RECTANGLE, align=PP_ALIGN.LEFT)
    box(slide, 10.98, 2.65, 0.42, 0.45, fill=AMBER, shape=MSO_SHAPE.RIGHT_ARROW)
    box(slide, 11.48, 2.2, 1.25, 1.35, "Text alert only", AMBER, 18, DARK)

    text(slide, 0.6, 3.95, 7.4, 0.35, f"People without gear, on {show(photos)} unseen test photos", 18, WHITE, True)
    rows = [["", "Total", "Caught", "Not noticed", "Can't tell", "False alarms"]]
    rows += [[name] + [show(v) for v in violation_row(gear)] for name, gear in (("No helmet", "helmet"), ("No vest", "vest"))]
    table(slide, 0.6, 4.4, [1.5, 1.15, 1.15, 1.15, 1.15, 1.4], 0.62, rows, [WHITE, WHITE, GREEN, RED, AMBER, RED], 18)

    events, caught = read("clips", "events"), read("clips", "caught")
    missed = None if None in (events, caught) else events - caught
    box(slide, 8.4, 3.95, 4.33, 1.0, [
        (f"Clips: {show(caught)} of {show(events)} events caught", 18, GREEN, True),
        (f"{show(missed)} missed, {show(read('clips', 'false_alerts'))} false, {show(read('clips', 'repeated_alerts'))} repeated",
         16, WHITE, False)], align=PP_ALIGN.LEFT)
    (cpu, cpu_95), (gpu, gpu_95) = speed("cpu"), speed("gpu")
    box(slide, 8.4, 5.1, 4.33, 1.55, [
        (f"Speed: CPU {cpu}, GPU {gpu}", 18, AMBER, True), (f"95% within: CPU {cpu_95}, GPU {gpu_95}", 16, WHITE, False),
        (f"Laptop simulation: {hardware('cpu')} / {hardware('gpu')}", 14, GREY, False)], align=PP_ALIGN.LEFT)
    images = {part: show(read("dataset", "images", part)) for part in ("train", "val")}
    source(slide, f"Trained on {images['train']} photos; limits chosen on {images['val']} other photos. "
                  f"Box quality (mAP50): {show(read('test', 'map50'), '{:.2f}')} test, "
                  f"{show(read('validation', 'map50'), '{:.2f}')} validation. Clips are synthetic. "
                  "Data: Ultralytics Construction-PPE, CC BY 4.0, changed by us.")


def slide_5(deck):
    slide = new_slide(deck, 5, "Market & Business Potential", "Use the cameras a site already has",
        "India had about 218,500 factories in operation in 2024-25, and almost 10,500 new robots were installed in 2025. "
        "This shows how many sites exist, not how many would buy from us. "
        "Our idea is a small paid pilot on existing cameras, and then a fee per camera. "
        "This is our assumption, and no customer has confirmed it yet. "
        "For a closed product we need a paid Ultralytics licence, or a model with an Apache 2.0 licence.")
    # These two facts are copied from docs/SOURCES.md (facts 3 and 4).
    box(slide, 0.6, 1.75, 5.6, 2.35, [("218,543", 54, DARK, True), ("factories in operation in India, 2024-25", 18, DARK, False)], AMBER)
    box(slide, 0.6, 4.3, 5.6, 2.35, [("Almost 10,500", 44, WHITE, True), ("new industrial robots in India in 2025, up 15%", 18, GREY, False)])
    text(slide, 6.7, 1.75, 6.0, 0.4, "Business idea (our assumption)", 20, AMBER, True)
    steps = [("1", "Paid pilot", "a few cameras, one area"), ("2", "Fee per camera", "software and updates"),
             ("3", "Setup service", "draw zones, connect alerts")]
    for i, (number, what, detail) in enumerate(steps):
        y = 2.3 + i * 1.08
        box(slide, 6.7, y, 6.03, 0.96)
        box(slide, 6.9, y + 0.18, 0.6, 0.6, number, AMBER, 20, DARK, shape=MSO_SHAPE.OVAL)
        text(slide, 7.75, y + 0.08, 4.8, 0.82, [(what, 20, WHITE, True), (detail, 16, GREY, False)], middle=True)
    box(slide, 6.7, 5.6, 6.03, 1.05, [("Before we sell a closed product", 18, WHITE, True),
        ("Paid Ultralytics licence, or switch to an Apache 2.0 model", 16, GREY, False)], fill=None, outline=LINE, align=PP_ALIGN.LEFT)
    source(slide, "Sources: MoSPI, Annual Survey of Industries 2024-25; International Federation of Robotics, World Robotics 2026. "
                  "These are not sales forecasts.")


def slide_6(deck):
    cameras, mbps, alerts, size, fps = 8, 4, 50, 500, 2  # our assumptions, shown on the slide
    video_gb, alerts_mb = data_per_day(cameras, mbps, alerts, size)
    speeds = [read(f"latency_{place}", "ppe", "total", "median_ms") for place in ("cpu", "gpu")]
    cpu, gpu = (show(None if ms is None else most_cameras(fps, ms)) for ms in speeds)
    clips = show(read("clips", "clips") and len(read("clips", "clips")))
    slide = new_slide(deck, 6, "Scalability & Future Scope", "More cameras, but still only text leaves the site",
        "If eight cameras sent full video to a cloud, that would be a lot of data each day. "
        "With local detection, only short text alerts need to leave. "
        "These two numbers are calculated from our assumptions, not measured. "
        "A site can grow by adding one local box per area. "
        "The camera number is a laptop simulation, so we must still test a real edge device.")
    # The boxes are not to scale: the true difference is far too large to draw.
    box(slide, 0.6, 1.75, 3.6, 2.9, [(f"{video_gb:,.0f} GB", 44, WHITE, True), ("per day if all video", 18, GREY, False),
        ("goes to a cloud", 18, GREY, False)])
    text(slide, 4.25, 2.9, 0.8, 0.5, "vs", 24, GREY, True, PP_ALIGN.CENTER)
    box(slide, 5.1, 1.75, 3.0, 2.9, [(f"{alerts_mb:.1f} MB", 44, DARK, True), ("per day for", 18, DARK, False),
        ("text alerts only", 18, DARK, False)], AMBER)
    box(slide, 8.6, 1.75, 4.13, 2.9, [(f"{cpu} to {gpu}", 44, GREEN, True), (f"cameras at {fps} pictures per second", 18, WHITE, False),
        ("Laptop simulation: processor", 14, GREY, False), ("to graphics card", 14, GREY, False)])
    steps = [("Now", f"One laptop, {clips} test clips"), ("Next", "One small local box per area"), ("Later", "Many sites, one alert view")]
    for i, (when, what) in enumerate(steps):
        box(slide, 0.6 + i * 4.1, 5.0, 3.95, 1.3, [(when, 20, AMBER, True), (what, 18, WHITE, False)],
            shape=MSO_SHAPE.PENTAGON, align=PP_ALIGN.LEFT)
    source(slide, f"Calculated, not measured. Our assumptions: {cameras} cameras, {mbps} Mbit/s video each (1080p, Reolink guide), "
                  f"{alerts} alerts per camera per day, {size} bytes per alert.")


def slide_7(deck):
    slide = new_slide(deck, 7, "If We Had More Time", "Next stop: a real floor, with real mistakes",
        "Our biggest gap is real factory video, because our clips are synthetic. "
        "Next we would measure speed on a real small device. "
        "We would also read the robot signal from the machine, because today it is a switch in our app. "
        "The table shows where we catch the least today, so we know what to improve first.")
    steps = [("Real video", "from a pilot site, with consent"), ("Real edge device", "speed, heat, long runs"),
             ("Real robot signal", "now it is a switch in the app"), ("More hard photos", "dark, crowded, far away")]
    for i, (what, detail) in enumerate(steps):
        x = 0.6 + i * 3.1
        box(slide, x, 1.8, 0.6, 0.6, str(i + 1), AMBER, 22, DARK, shape=MSO_SHAPE.OVAL)
        if i < 3:
            box(slide, x + 0.75, 2.08, 2.2, 0.04, fill=LINE, shape=MSO_SHAPE.RECTANGLE)
        text(slide, x, 2.55, 2.8, 0.95, [(what, 22, WHITE, True), (detail, 16, GREY, False)])
    text(slide, 0.6, 3.95, 7, 0.35, "Where we catch the least today", 18, WHITE, True)
    rows = [("Condition", "Caught", "False alarms")] + hardest_conditions()
    table(slide, 0.6, 4.4, [4.0, 1.5, 1.5], 0.55, rows, [WHITE, GREEN, RED], 18)
    picture(slide, SHOTS / "results.png", 8.0, 3.95, 4.73, 2.7, "The honest error report in the ZoneGuard app")
    source(slide, "Test photos, helmet and vest counted together. Dark and blurred versions were made by us from the same photos.")


def main():
    deck = new_deck()
    for make in (slide_1, slide_2, slide_3, slide_4, slide_5, slide_6, slide_7):
        make(deck)
    OUT.parent.mkdir(exist_ok=True)
    deck.core_properties.title = "ZoneGuard - IND04"
    deck.core_properties.author = ""
    deck.core_properties.last_modified_by = ""
    deck.save(OUT)
    words = [shape.text_frame.text for s in deck.slides for shape in s.shapes if shape.has_text_frame]
    words += [cell.text for s in deck.slides for shape in s.shapes if shape.has_table for cell in shape.table.iter_cells()]
    print("Saved", OUT, "-", sum(PENDING in w.lower() for w in words), "places still pending")


if __name__ == "__main__":
    main()
