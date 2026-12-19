"""Follow each person from frame to frame by comparing box overlap."""


def overlap(a, b):
    """Shared area divided by total area of two boxes (0 = apart, 1 = identical)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


class Tracker:
    """Gives each person a number and keeps it, even when the person is missed for a few frames."""

    def __init__(self, min_overlap=0.25, keep_frames=10):
        self.min_overlap, self.keep_frames = min_overlap, keep_frames
        self.tracks = {}   # id -> (box, frames since last seen)
        self.next_id = 1

    def update(self, people):
        pairs = sorted(
            ((overlap(box, p.box), track_id, i)
             for track_id, (box, _) in self.tracks.items() for i, p in enumerate(people)),
            reverse=True,
        )
        used_tracks, used_people = set(), set()
        for score, track_id, i in pairs:
            if score < self.min_overlap:
                break
            if track_id in used_tracks or i in used_people:
                continue
            people[i].id = track_id
            used_tracks.add(track_id)
            used_people.add(i)

        for i, person in enumerate(people):
            if i not in used_people:
                person.id = self.next_id
                self.next_id += 1
        seen = {p.id: (p.box, 0) for p in people}
        missed = {t: (box, n + 1) for t, (box, n) in self.tracks.items()
                  if t not in seen and n < self.keep_frames}
        self.tracks = {**missed, **seen}
        return people
