"""Look back over a whole checked video: count each person once and give steady answers."""
from dataclasses import replace
from statistics import median

from rules import MIN_PERSON_HEIGHT, MISSING, UNCLEAR, WEARING

COUNT_AFTER = 0.7   # seconds; somebody who is in view for a shorter time is not counted
LONGEST_GAP = 1.0   # seconds; the box slides on when a person is missed for a shorter time


def number_people(checks, alerts, per_second):
    """checks: (second, people, heads) of each checked picture. Returns ({number: path}, alerts with the new numbers).

    A path is [(second, person), ...]. Counted people get 1, 2, 3, ... in the order of their appearance.
    The paths of all others have names that start with "x".
    """
    found = {}
    for second, people, _ in checks:
        for person in people:
            found.setdefault(person.id, []).append((second, person))
    paths, names, total = {}, {}, 0
    for number, path in found.items():
        height = median(p.box[3] - p.box[1] for _, p in path)
        counted = len(path) / per_second >= COUNT_AFTER and height >= MIN_PERSON_HEIGHT
        total += counted
        names[f"Person {number}"] = name = total if counted else f"x{number}"
        paths[name] = path
    kept = [replace(a, who=f"Person {names[a.who]}" if a.who in names else a.who) for a in alerts if isinstance(names.get(a.who, 0), int)]
    return paths, kept


def people_at(second, paths, alerts, step):
    """Everybody in view at this second. Boxes slide between two checks, and a problem shows for as long as its alert lasts."""
    people = []
    for number, path in paths.items():
        if not path[0][0] - step < second < path[-1][0] + step:
            continue
        before = max((p for p in path if p[0] <= second), key=lambda p: p[0], default=path[0])
        after = min((p for p in path if p[0] > second), key=lambda p: p[0], default=path[-1])
        gap = after[0] - before[0]
        if gap > LONGEST_GAP and step < second - before[0] and step < after[0] - second:
            continue
        part = (second - before[0]) / gap if 0 < gap <= LONGEST_GAP else round(second - before[0] > step)
        slide = lambda a, b: tuple(v + (w - v) * part for v, w in zip(a, b)) if a and b else a or b
        a, b = before[1], after[1]
        problems = [(x.kind, x.text) for x in alerts if x.who == f"Person {number}" and x.start <= second and (x.end is None or second < x.end)]
        people.append(replace(a, id=number if isinstance(number, int) else 0, box=slide(a.box, b.box), head=slide(a.head, b.head), problems=problems, unclear=[]))
    return people


def steady_answer(number, kind, path, alerts):
    """One answer for the whole video. "Missing" needs an alert; a few pictures without gear are not enough to accuse anybody."""
    if any(a.who == f"Person {number}" and a.kind == kind for a in alerts):
        return MISSING
    answers = [getattr(person, kind) for _, person in path]
    return WEARING if answers.count(WEARING) > answers.count(MISSING) else UNCLEAR
