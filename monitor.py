"""Put the parts together: picture -> detections -> people -> rules -> alerts -> drawing."""
from collections import deque
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rules import SEVERITY, UNKNOWN_ZONE, AlertLog, check_scene, heading_into, scene_problems
from tracker import STILL, Tracker

DARK = 25    # average brightness (0 to 255) below which a camera counts as dark or covered
BLURRY = 15  # sharpness value below which a camera counts as blurred or blocked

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


def level_of(person):
    """The highest severity of this person's problems, or 0."""
    return max((SEVERITY[kind] for kind, _ in person.problems), default=0)


def blur_faces(image, people, heads=()):
    """Blur the face of every person, and below every other helmet or bare head. No face is searched for or recognised."""
    places = []
    for person in people:
        x1, y1, x2, y2 = person.box
        width, height = x2 - x1, y2 - y1
        if not person.head:  # guess the place of the face from the whole body
            places.append((x1 + 0.15 * width, y1 + 0.06 * height, x2 - 0.15 * width, y1 + 0.19 * height))
    for x1, y1, x2, y2 in [*(p.head for p in people if p.head), *heads]:  # a helmet box ends above the face
        places.append((x1, y1 + 0.35 * (y2 - y1), x2, max(y1 + 1.4 * (x2 - x1), y2)))
    for place in places:
        a, c, b, d = (max(int(v), 0) for v in place)
        part = image[c:d, a:b]
        if part.size:
            size = max((b - a) // 3 | 1, 3)
            image[c:d, a:b] = cv2.GaussianBlur(part, (size, size), 0)


def draw(image, people, zones, robot_running, heads=()):
    """Return a copy of the picture with blurred faces, zones, people and short labels."""
    out = image.copy()
    height, width = out.shape[:2]
    unit = max(width, height) / 960  # keeps lines and letters readable at every size
    blur_faces(out, people, heads)
    picture = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    pen, labels = ImageDraw.Draw(picture, "RGBA"), []
    for zone in (z for z in zones if not z.everywhere):
        points, closed = [(x * width, y * height) for x, y in zone.points], zone.robot and robot_running
        pen.polygon(points, fill=(*RED, 60) if closed else None)
        pen.line([*points, points[0]], fill=RED if closed else WHITE, width=round(2 * unit))
        state = (", robot running" if robot_running else ", robot stopped") if zone.robot else ""
        labels.append((zone.name + state, min(x for x, _ in points), max(y for _, y in points), RED if closed else PALE))
    for person in people:
        x1, y1, x2, y2 = person.box
        colour = FILL[level_of(person)]
        pen.rectangle((x1, y1, x2, y2), outline=colour, width=round((3 if person.problems else 2) * unit))
        text = f"{person.id or ''}  {', '.join(short_reasons(person))}".strip()
        if text:
            labels.append((text, x1, y1, colour))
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


class CameraMonitor:
    """Follows one camera over time."""

    def __init__(self, name, zones, frames_per_second):
        self.zones = zones
        self.tracker = Tracker(frames_per_second)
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

    def step(self, now, detections, size, robot_running, problem=None, move=STILL):
        """Handle one frame. move: how the camera itself moved since the last one. Returns (people, new alerts)."""
        if problem:  # a blind camera must not look like a safe camera
            return [], self.log.update(now, [("Camera", "camera", problem, "whole camera")])
        detections, numbers = self.tracker.update(detections, move)
        people = check_scene(detections, self.zones, size, robot_running)
        for person, number in zip(people, numbers):
            person.id = number
        if robot_running:
            self._warn_before_entry(now, people, size)
        return people, self.log.update(now, scene_problems(people))
