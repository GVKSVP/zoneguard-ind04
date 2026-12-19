"""Put the parts together: picture -> detections -> people -> rules -> alerts -> drawing."""
from collections import deque
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rules import MISSING, SEVERITY, UNKNOWN_ZONE, WEARING, AlertLog, check_scene, heading_into, scene_problems
from tracker import Tracker

DARK = 25    # average brightness (0 to 255) below which a camera counts as dark or covered
BLURRY = 15  # sharpness value below which a camera counts as blurred or blocked

ANSWER, CANT_TELL = {WEARING: "wearing", MISSING: "missing"}, "can't tell"
RED, YELLOW, WHITE, PALE, INK = (200, 16, 46), (242, 183, 0), (255, 255, 255), (228, 231, 230), (27, 31, 32)
FILL = [WHITE, YELLOW, YELLOW, RED]  # by severity: 0 = nothing wrong, so no colour
FONT = Path(__file__).parent / "static" / "fonts" / "Barlow-SemiBold.ttf"


def camera_problem(image):
    """Say why a camera cannot be trusted right now, or return None."""
    grey = cv2.cvtColor(cv2.resize(image, (320, 214)), cv2.COLOR_BGR2GRAY)
    if grey.mean() < DARK:
        return "picture is too dark or the lens is covered"
    if cv2.Laplacian(grey, cv2.CV_64F).var() < BLURRY:
        return "picture is blurred or blocked"
    return None


def status_of(person):
    """One word for a person, the worst answer first."""
    return "PROBLEM" if person.problems else "CHECK" if person.unclear else "OK"


def level_of(person):
    """The highest severity of this person's problems, or 0."""
    return max((SEVERITY[kind] for kind, _ in person.problems), default=0)


def blur_faces(image, people):
    """Blur the face part of every person box. No face is ever searched for or recognised."""
    for person in people:
        x1, y1, x2, y2 = person.box
        width, height = x2 - x1, y2 - y1
        a, b = int(x1 + 0.15 * width), int(x2 - 0.15 * width)
        c, d = int(y1 + 0.06 * height), int(y1 + 0.19 * height)
        part = image[c:d, a:b]
        if part.size:
            size = max((b - a) // 3 | 1, 3)
            image[c:d, a:b] = cv2.GaussianBlur(part, (size, size), 0)


def draw(image, people, zones, robot_running):
    """Return a copy of the picture with blurred faces, zones, people and short labels."""
    out = image.copy()
    height, width = out.shape[:2]
    unit = max(width, height) / 960  # keeps lines and letters readable at every size
    blur_faces(out, people)
    picture = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    pen, labels = ImageDraw.Draw(picture, "RGBA"), []
    for zone in zones:
        points, closed = [(x * width, y * height) for x, y in zone.points], zone.robot and robot_running
        pen.polygon(points, fill=(*RED, 60) if closed else None)
        pen.line([*points, points[0]], fill=RED if closed else WHITE, width=round(2 * unit))
        state = (", robot running" if robot_running else ", robot stopped") if zone.robot else ""
        labels.append((zone.name + state, min(x for x, _ in points), max(y for _, y in points), RED if closed else PALE))
    for person in people:
        x1, y1, x2, y2 = person.box
        colour = FILL[level_of(person)]
        pen.rectangle((x1, y1, x2, y2), outline=colour, width=round((3 if person.problems else 2) * unit))
        labels.append((f"{person.id}  {', '.join(short_reasons(person))}".strip(), x1, y1, colour))
    for text, x, bottom, colour in labels:  # last, so that no line crosses a text
        _label(pen, text, x, bottom, colour, round(17 * unit), width)
    return cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)


def short_reasons(person):
    words = {"robot": "in robot zone", "approach": "heading for robot zone", "forklift": "near forklift", "helmet": "no helmet", "vest": "no vest"}
    if person.problems:
        return [words[k] for k, _ in person.problems]
    return [f"{u}?" for u in person.unclear]


@cache
def _font(size):
    return ImageFont.truetype(str(FONT), size)


def _label(pen, text, x, bottom, colour, size, picture_width):
    wide, high = pen.textlength(text, _font(size)) + size * 0.7, size * 1.4
    x, bottom = min(max(x, 0), max(picture_width - wide, 0)), max(bottom, high)
    pen.rectangle((x, bottom - high, x + wide, bottom), fill=colour)
    pen.text((x + size * 0.35, bottom - high / 2), text, WHITE if colour == RED else INK, _font(size), anchor="lm")


def summary(person):
    """One table row for a person, in words and icons."""
    return {
        "Person": person.id,
        "Result": {"OK": "OK", "CHECK": "Needs a human check", "PROBLEM": "Problem"}[status_of(person)],
        "Helmet": ANSWER.get(person.helmet, CANT_TELL),
        "Vest": ANSWER.get(person.vest, CANT_TELL),
        "Zone": {None: "outside zones", UNKNOWN_ZONE: CANT_TELL}.get(person.zone, person.zone),
        "Why": "; ".join([text for _, text in person.problems] + [f"cannot judge {u}" for u in person.unclear]) or "-",
    }


class CameraMonitor:
    """Follows one camera over time."""

    def __init__(self, name, zones, frames_per_second):
        self.zones = zones
        self.tracker = Tracker(keep_frames=round(frames_per_second * 1.5))
        window = max(round(frames_per_second), 4)  # look back one second
        self.log = AlertLog(name, need=round(window * 0.6), window=window)
        self.paths = {}  # person number -> feet positions during the last second
        self.window = window

    def _warn_before_entry(self, now, people, size):
        robot_zones = [z.name for z in self.zones if z.robot]
        for person in people:
            x1, _, x2, y2 = person.box
            path = self.paths.setdefault(person.id, deque(maxlen=self.window + 1))
            path.append((now, (x1 + x2) / 2 / size[0], y2 / size[1]))
            if person.zone == UNKNOWN_ZONE or person.zone in robot_zones:
                continue
            target = heading_into(path, self.zones)
            if target:
                person.problems.append(("approach", f"heading for {target}, robot is running"))

    def step(self, now, detections, size, robot_running, problem=None):
        """Handle one frame. Returns (people, new alerts)."""
        if problem:  # a blind camera must not look like a safe camera
            return [], self.log.update(now, [("Camera", "camera", problem, "whole camera")])
        people = self.tracker.update(check_scene(detections, self.zones, size, robot_running))
        if robot_running:
            self._warn_before_entry(now, people, size)
        return people, self.log.update(now, scene_problems(people))
