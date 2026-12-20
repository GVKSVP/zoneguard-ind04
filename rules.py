"""Safety rules in plain code. There is no AI in this file.

1. judge_gear: which helmet or vest belongs to which person, and is it worn, missing or unclear?
2. zone_of:    which floor zone are the person's feet in?
3. check_scene: which rules are broken in this picture?
4. AlertLog:   turn flickering frame results into one steady alert per event.

A box is (x1, y1, x2, y2) in pixels. A zone's points are fractions (0 to 1) of the picture size.
"""
from collections import deque
from dataclasses import dataclass, field

WEARING, MISSING, UNCLEAR = "wearing", "missing", "can't tell"
UNKNOWN_ZONE = "can't tell"
WHOLE_PICTURE = [(0, 0), (1, 0), (1, 1), (0, 1)]

MIN_PERSON_HEIGHT = 40   # pixels; a smaller person cannot be judged fairly
HEAD_PART = 0.35         # a worn helmet has its centre in the top 35% of the person
BODY_PART = (0.10, 0.75) # a worn vest has its centre between these heights of the person
LOOK_AHEAD = 2.0         # seconds: warn when a person will reach the robot zone this soon
FORKLIFT_GAP = 0.5       # "too close" = feet within half a body height of the forklift

SEVERITY = {"robot": 3, "approach": 2, "forklift": 2, "helmet": 2, "vest": 1, "camera": 1}
SEVERITY_NAME = {3: "CRITICAL", 2: "HIGH", 1: "MEDIUM"}


@dataclass
class Detection:
    label: str
    score: float
    box: tuple


@dataclass
class Zone:
    name: str
    points: list              # [(x, y), ...] as fractions of the picture
    needs: tuple = ()         # gear that is required here: "helmet", "vest"
    robot: bool = False       # nobody may enter while the robot runs

    @property
    def everywhere(self):
        """Does the zone cover the whole picture? Then it does not matter where the feet are."""
        return self.points == WHOLE_PICTURE


@dataclass
class Person:
    box: tuple
    helmet: str = UNCLEAR
    vest: str = UNCLEAR
    zone: str | None = None   # zone name, None (in no zone) or UNKNOWN_ZONE
    id: int = 0
    head: tuple | None = None # the helmet or bare head, when it was found
    problems: list = field(default_factory=list)  # list of (kind, text)
    unclear: list = field(default_factory=list)   # things a human must check


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _on_body_part(kind, item, person):
    """Is this helmet (or vest) box where a worn helmet (or vest) would be on this person?"""
    x1, y1, x2, y2 = person
    width, height = x2 - x1, y2 - y1
    cx, cy = _centre(item)
    down = (cy - y1) / height
    if not x1 <= cx <= x2:
        return False
    if kind == "helmet":
        # A helmet wider than the person, or tiny, is not on this head.
        size_ok = 0.12 * width <= item[2] - item[0] <= width
        return -0.05 <= down <= HEAD_PART and size_ok
    return BODY_PART[0] <= down <= BODY_PART[1]


def wearer(kind, item, people):
    """The person who wears this item: the best-placed one, or None."""
    fits = [i for i, p in enumerate(people) if _on_body_part(kind, item, p.box)]
    if not fits:
        return None
    cx, cy = _centre(item)

    def distance(i):
        x1, y1, x2, y2 = people[i].box
        height = y2 - y1
        usual_y = y1 + height * (0.08 if kind == "helmet" else 0.38)
        return (((cx - (x1 + x2) / 2) ** 2 + (cy - usual_y) ** 2) ** 0.5) / height

    return min(fits, key=distance)


def judge_gear(detections):
    """Return one Person for each detected person, with helmet and vest judged."""
    people = [Person(d.box) for d in detections if d.label == "person"]
    evidence = {}  # (person number, "helmet" or "vest") -> {WEARING: score, MISSING: score}
    for d in detections:
        kind = d.label.removeprefix("no_")
        if kind not in ("helmet", "vest"):
            continue
        owner = wearer(kind, d.box, people)
        if owner is not None:
            answer = MISSING if d.label.startswith("no_") else WEARING
            scores = evidence.setdefault((owner, kind), {})
            scores[answer] = max(scores.get(answer, 0), d.score)
            if kind == "helmet":
                people[owner].head = people[owner].head or d.box

    for i, person in enumerate(people):
        if person.box[3] - person.box[1] < MIN_PERSON_HEIGHT:
            continue  # too small: everything stays "can't tell"
        for kind in ("helmet", "vest"):
            scores = evidence.get((i, kind), {})
            wearing, missing = scores.get(WEARING, 0), scores.get(MISSING, 0)
            # No evidence, or two answers that are almost equally strong, stays "can't tell".
            if abs(wearing - missing) >= 0.15:
                setattr(person, kind, WEARING if wearing > missing else MISSING)
    return people


def inside(point, polygon):
    """Is the point inside the polygon? Counts how many edges a line to the right crosses."""
    x, y = point
    result = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            result = not result
    return result


def feet_hidden(person, people, picture_size):
    """Feet are hidden when the picture cuts them off or a nearer person stands in front."""
    x1, _, x2, y2 = person.box
    width, height = picture_size
    if y2 >= height * 0.99:
        return True
    foot = ((x1 + x2) / 2, y2)
    return any(
        o is not person and o.box[3] > y2 and o.box[0] < foot[0] < o.box[2] and o.box[1] < foot[1]
        for o in people
    )


def zone_of(person, people, zones, picture_size):
    """Name of the zone under the person's feet. A robot zone wins when zones overlap."""
    if not zones:
        return None
    everywhere = [z for z in zones if z.everywhere]
    if feet_hidden(person, people, picture_size):
        return everywhere[0].name if everywhere and not any(z.robot for z in zones) else UNKNOWN_ZONE
    x1, _, x2, y2 = person.box
    foot = ((x1 + x2) / 2 / picture_size[0], y2 / picture_size[1])
    found = [z for z in zones if inside(foot, z.points)]
    found.sort(key=lambda z: (not z.robot, z.everywhere))
    return found[0].name if found else None


def heading_into(path, zones):
    """Name of the robot zone that this person will enter soon if they keep walking like now, or None.

    path: the last feet positions [(second, x, y), ...], with x and y as fractions of the picture.
    """
    if len(path) < 3 or path[-1][0] - path[0][0] < 0.5:
        return None  # seen too briefly to know the direction
    (t1, x1, y1), (t2, x2, y2) = path[0], path[-1]
    speed_x, speed_y = (x2 - x1) / (t2 - t1), (y2 - y1) / (t2 - t1)
    for step in range(1, 9):
        ahead = LOOK_AHEAD * step / 8
        point = x2 + speed_x * ahead, y2 + speed_y * ahead
        for zone in zones:
            if zone.robot and inside(point, zone.points):
                return zone.name
    return None


def near_forklift(person, forklifts):
    """Are the feet close to a forklift on the floor? The driver (inside the box) is skipped."""
    x1, y1, x2, y2 = person.box
    foot_x, reach = (x1 + x2) / 2, (y2 - y1) * FORKLIFT_GAP
    for fx1, fy1, fx2, fy2 in forklifts:
        driver = fx1 < foot_x < fx2 and fy1 < y2 < fy2 - 0.1 * (fy2 - fy1)
        if not driver and fx1 - reach < foot_x < fx2 + reach and abs(y2 - fy2) < reach:
            return True
    return False


def check_scene(detections, zones, picture_size, robot_running):
    """Judge every person in one picture and list the broken rules."""
    people = judge_gear(detections)
    forklifts = [d.box for d in detections if d.label == "forklift"]
    by_name = {z.name: z for z in zones}
    for person in people:
        person.zone = zone_of(person, people, zones, picture_size)
        if person.zone == UNKNOWN_ZONE:
            person.unclear.append("zone (feet hidden)")
        zone = by_name.get(person.zone)
        if zone and zone.robot and robot_running:
            person.problems.append(("robot", "inside robot zone while robot is running"))
        for kind in zone.needs if zone else ():
            answer = getattr(person, kind)
            if answer == MISSING:
                person.problems.append((kind, f"no {kind}"))
            elif answer == UNCLEAR:
                person.unclear.append(kind)
        if near_forklift(person, forklifts):
            person.problems.append(("forklift", "very close to a forklift"))
    return people


@dataclass
class Alert:
    kind: str
    text: str
    who: str
    zone: str
    camera: str
    start: float              # seconds
    end: float | None = None  # None while the problem is still there

    @property
    def severity(self):
        return SEVERITY[self.kind]


class AlertLog:
    """One alert per event.

    An alert starts when the problem was seen in `need` of the last `window` frames, and ends
    when none of the last `window` frames show it. Single wrong frames therefore change nothing.
    """

    def __init__(self, camera, need=5, window=8):
        self.camera, self.need, self.window = camera, need, window
        self.recent = {}   # (who, kind) -> last True/False results
        self.open = {}     # (who, kind) -> Alert that has not ended
        self.alerts = []

    def update(self, now, problems):
        """problems: list of (who, kind, text, zone) in this frame. Returns new alerts."""
        seen = {(who, kind): (text, zone) for who, kind, text, zone in problems}
        new = []
        for key in set(self.recent) | set(seen):
            history = self.recent.setdefault(key, deque(maxlen=self.window))
            history.append(key in seen)
            if key in self.open:
                if len(history) == self.window and not any(history):
                    self.open.pop(key).end = now
            elif key in seen and sum(history) >= self.need:
                text, zone = seen[key]
                alert = Alert(key[1], text, key[0], zone, self.camera, now)
                self.open[key] = alert
                self.alerts.append(alert)
                new.append(alert)
            if not any(history):
                del self.recent[key]
        return new


def scene_problems(people):
    """The (who, kind, text, zone) list that AlertLog.update expects."""
    return [(f"Person {p.id}", kind, text, p.zone if p.zone not in (None, UNKNOWN_ZONE) else "outside zones")
            for p in people for kind, text in p.problems]
