"""Follow each person from picture to picture, also when the camera moves or somebody steps in front."""
from dataclasses import dataclass
from itertools import count
from math import hypot

import cv2
import numpy as np

from rules import Detection, wearer

STILL = (1, 0, 0)     # a camera movement: zoom, pixels to the right, pixels down
KEEP_SECONDS = 2.5    # a lost person keeps their number this long
WALK = 0.8            # body heights that a person can walk in one second
TOLERANCE = 0.15      # body heights that a box can jump without any walking
HEAD_REACH = 1.2      # a helmet without a person belongs to a lost head within this many head widths
SURE_AFTER = 3        # pictures; the number of a shorter find is used again


def overlap(a, b):
    """Shared area divided by total area of two boxes (0 = apart, 1 = identical)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def camera_move(before, now, people=()):
    """How the whole picture moved between two pictures. Points on people are left out, because people walk."""
    scale = 424 / before.shape[1]
    small = [cv2.cvtColor(cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for p in (before, now)]
    background = np.full(small[0].shape, 255, np.uint8)
    for box in people:
        x1, y1, x2, y2 = (max(int(v * scale), 0) for v in box)
        background[y1:y2, x1:x2] = 0
    points = cv2.goodFeaturesToTrack(small[0], 200, 0.01, 8, mask=background)
    if points is None or len(points) < 10:
        return STILL
    moved, found, _ = cv2.calcOpticalFlowPyrLK(*small, points, None)
    found = found.ravel() == 1
    matrix = cv2.estimateAffinePartial2D(points[found], moved[found])[0] if found.sum() >= 10 else None
    if matrix is None:
        return STILL
    (zoom, _, right), (turn, _, down) = matrix.tolist()
    return hypot(zoom, turn), right / scale, down / scale


def shifted(box, move):
    zoom, right, down = move
    return box[0] * zoom + right, box[1] * zoom + down, box[2] * zoom + right, box[3] * zoom + down


def carried(box, old_head, new_head):
    """Move and zoom the box of a person together with their head."""
    zoom = min(max((new_head[2] - new_head[0]) / (old_head[2] - old_head[0]), 0.8), 1.25)
    (old_x, old_y), (x, y) = centre(old_head), centre(new_head)
    return shifted(box, (zoom, x - old_x * zoom, y - old_y * zoom))


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def apart(a, b):
    (x1, y1), (x2, y2) = centre(a), centre(b)
    return hypot(x1 - x2, y1 - y2)


def same_size(a, b, least):
    return least <= a / b <= 1 / least


def best_pairs(fits):
    """Take the best (fit, number, place) first and use each number and place once. Returns {place: number}."""
    chosen = {}
    for fit, number, place in sorted(fits, reverse=True):
        if fit > 0 and place not in chosen and number not in chosen.values():
            chosen[place] = number
    return chosen


@dataclass
class Track:
    box: tuple
    head: tuple | None = None  # the helmet or bare head, when it was found
    seen: int = 0              # in this many pictures
    missed: int = 0            # pictures since the person was last found


class Tracker:
    """Gives each person a number and keeps it, also when the person is hidden for a moment."""

    def __init__(self, pictures_per_second=8):
        self.rate = pictures_per_second
        self.tracks = {}   # number -> Track
        self.used = set()  # numbers that belong to one person for good

    def fit(self, track, box, head):
        """1 = exactly where this person is expected, 0 = too far away. A person who was missed may have walked on."""
        height, old_height = box[3] - box[1], track.box[3] - track.box[1]
        if head and track.head:
            distance, similar = apart(head, track.head), same_size(head[2] - head[0], track.head[2] - track.head[0], 0.6)
        else:  # legs are often hidden, so compare the middle of the upper edges
            edge = lambda b: (b[0], b[1], b[2], b[1])
            distance, similar = apart(edge(box), edge(track.box)), same_size(height, old_height, 0.5)
        reach = (TOLERANCE + WALK * (track.missed + 1) / self.rate) * max(height, old_height)
        near = max(1 - distance / reach, 0) if similar else 0
        return (overlap(box, track.box) + near) / 2

    def update(self, detections, move=STILL):
        """Returns (detections, numbers of the people in them, in the same order).

        The detections get an extra box for a person who was lost while their helmet is still found.
        """
        for track in self.tracks.values():
            track.box, track.head = shifted(track.box, move), track.head and shifted(track.head, move)

        people = [d for d in detections if d.label == "person"]
        heads, loose = {}, []  # place in people -> head; heads without a person
        for d in detections:
            if d.label in ("helmet", "no_helmet"):
                owner = wearer("helmet", d.box, people)
                if owner is None:
                    loose.append(d.box)
                else:
                    heads.setdefault(owner, d.box)

        numbers = best_pairs((self.fit(track, p.box, heads.get(i)), n, i) for n, track in self.tracks.items() for i, p in enumerate(people))
        lost = {n: t for n, t in self.tracks.items() if n not in numbers.values() and t.head}
        width = lambda box: box[2] - box[0]
        by_head = best_pairs((1 - apart(t.head, head) / width(head) / HEAD_REACH, n, i) for n, t in lost.items()
                             for i, head in enumerate(loose) if same_size(width(head), width(t.head), 0.6))
        found = len(people)
        for i, number in by_head.items():
            numbers[len(people)], heads[len(people)] = number, loose[i]
            people.append(Detection("person", 0.0, carried(lost[number].box, lost[number].head, loose[i])))

        for track in self.tracks.values():
            track.missed += 1
        for i, person in enumerate(people):
            if i not in numbers:
                numbers[i] = next(n for n in count(1) if n not in self.tracks and n not in self.used)
            track = self.tracks.setdefault(numbers[i], Track(person.box))
            track.box, track.head, track.seen = person.box, heads.get(i) or track.head, track.seen + 1
            if i < found:
                track.missed = 0
            if track.seen >= SURE_AFTER:
                self.used.add(numbers[i])
        self.tracks = {n: t for n, t in self.tracks.items() if t.missed <= KEEP_SECONDS * self.rate}
        return detections + people[found:], [numbers[i] for i in range(len(people))]
