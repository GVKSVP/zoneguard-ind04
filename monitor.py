"""Put the parts together: picture -> detections -> people -> rules -> alerts -> drawing."""
import cv2
import numpy as np

from rules import MISSING, UNKNOWN_ZONE, WEARING, AlertLog, check_scene, scene_problems
from tracker import Tracker

DARK = 25    # average brightness (0 to 255) below which a camera counts as dark or covered
BLURRY = 15  # sharpness value below which a camera counts as blurred or blocked

RED, GREEN, AMBER, BLUE = (60, 60, 225), (95, 165, 40), (20, 150, 235), (200, 130, 50)  # BGR


def camera_problem(image):
    """Say why a camera cannot be trusted right now, or return None."""
    grey = cv2.cvtColor(cv2.resize(image, (320, 214)), cv2.COLOR_BGR2GRAY)
    if grey.mean() < DARK:
        return "picture is too dark or the lens is covered"
    if cv2.Laplacian(grey, cv2.CV_64F).var() < BLURRY:
        return "picture is blurred or blocked"
    return None


def status_of(person):
    """One word and colour for a person, the worst answer first."""
    if person.problems:
        return "PROBLEM", RED
    if person.unclear:
        return "CHECK", AMBER
    return "OK", GREEN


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


def draw(image, people, zones, robot_running, blur=True, names=True):
    """Return a copy of the picture with zones, people and short labels."""
    out = image.copy()
    height, width = out.shape[:2]
    unit = max(width, height) / 960  # keeps lines and letters readable at every size
    if blur:
        blur_faces(out, people)

    layer = out.copy()
    corners = [np.array([(x * width, y * height) for x, y in z.points], np.int32) for z in zones]
    colours = [RED if z.robot and robot_running else BLUE for z in zones]
    for points, colour in zip(corners, colours):
        cv2.fillPoly(layer, [points], colour)
    out = cv2.addWeighted(layer, 0.18, out, 0.82, 0)
    for zone, points, colour in zip(zones, corners, colours):
        cv2.polylines(out, [points], True, colour, max(round(2 * unit), 1), cv2.LINE_AA)
        state = (" - ROBOT RUNNING" if robot_running else " - robot stopped") if zone.robot else ""
        x, y = points[points[:, 1].argmax()]
        _label(out, zone.name + state, (int(points[:, 0].min()) + 4, int(y) - 4), colour, unit * 0.9)

    for person in people:
        word, colour = status_of(person)
        x1, y1, x2, y2 = map(int, person.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, max(round(2 * unit), 1), cv2.LINE_AA)
        if names:
            reason = ", ".join(_short(person))
            _label(out, f"P{person.id} {word}" + (f": {reason}" if reason else ""), (x1, y1 - 3), colour, unit)
    return out


def _short(person):
    words = {"robot": "in robot zone", "forklift": "near forklift", "helmet": "no helmet", "vest": "no vest"}
    if person.problems:
        return [words[k] for k, _ in person.problems]
    return [f"{u}?" for u in person.unclear]


def _label(image, text, bottom_left, colour, unit):
    scale, thick = 0.5 * unit, max(round(1.3 * unit), 1)
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = min(max(bottom_left[0], 0), max(image.shape[1] - w - 6, 0))
    y = min(max(bottom_left[1], h + base + 2), image.shape[0] - 2)
    cv2.rectangle(image, (x, y - h - base - 2), (x + w + 6, y), colour, -1)
    cv2.putText(image, text, (x + 3, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)


def summary(person):
    """One table row for a person, in words and icons."""
    icon = {WEARING: "✅ wearing", MISSING: "❌ missing"}
    word, _ = status_of(person)
    return {
        "Person": person.id,
        "Result": {"OK": "✅ OK", "CHECK": "❔ needs a person to check", "PROBLEM": "⚠️ problem"}[word],
        "Helmet": icon.get(person.helmet, "❔ can't tell"),
        "Vest": icon.get(person.vest, "❔ can't tell"),
        "Zone": {None: "outside zones", UNKNOWN_ZONE: "❔ can't tell"}.get(person.zone, person.zone),
        "Why": "; ".join([text for _, text in person.problems] + [f"cannot judge {u}" for u in person.unclear]) or "-",
    }


class CameraMonitor:
    """Follows one camera over time."""

    def __init__(self, name, zones, frames_per_second):
        self.zones = zones
        self.tracker = Tracker(keep_frames=round(frames_per_second * 1.5))
        window = max(round(frames_per_second), 4)  # look back one second
        self.log = AlertLog(name, need=round(window * 0.6), window=window)

    def step(self, now, detections, size, robot_running, problem=None):
        """Handle one frame. Returns (people, new alerts)."""
        if problem:  # a blind camera must not look like a safe camera
            return [], self.log.update(now, [("Camera", "camera", problem, "whole camera")])
        people = self.tracker.update(check_scene(detections, self.zones, size, robot_running))
        return people, self.log.update(now, scene_problems(people))
