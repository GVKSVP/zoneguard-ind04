"""Make the synthetic camera clips and their answer key.

People are cut out of validation photos (the model never trained on them) and moved along a
planned path over a photo of a hall. Because we plan the path, we know the true events.
The robot is a small 3D model in metres.
"""
import json
import os
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from rules import LOOK_AHEAD, Person, Zone, inside, near_forklift

PHOTOS = Path("data/ppe/images")
CUTS = Path("data/cutouts")
OUT = Path("samples")
SHOW = Path("static")
W, H, FPS, SECONDS = 960, 640, 8, 14  # the model checks 8 pictures per second
SHOW_FPS = 24  # the app shows a smoother version with blurred faces

# name: (photo, which person counted from the left, wears helmet, wears vest)
PEOPLE = {
    "full_yellow": ("source-17e8cd16e", 0, True, True),
    "full_coffee": ("source-17e8cd16e", -1, True, True),
    "full_red": ("ultralytics-ppe-nov2026-049", 0, True, True),
    "helmet_only": ("source-4cd393d3d", 0, True, False),
    "helmet_only2": ("source-aaa3355b2", 0, True, False),
    "vest_only": ("ultralytics-ppe-nov2026-396", -1, False, True),
    "nothing": ("source-5ddf92ab1", 0, False, False),
    "nothing2": ("source-ce9bda3a2", 0, False, False),
}

# How to walk with one photo. x is a fraction of the width, heights are fractions of the body: middle of the body,
# line between the legs (at the hip, at the floor), standing foot, lifted foot (x, height), hip height
LEGS = {
    "full_yellow": (.51, (.51, .54), .30, (.70, .178), .45), "full_coffee": (.44, (.455, .375), .29, (.50, .155), .46),
    "full_red": (.47, (.475, .385), .20, (.66, .062), .345), "helmet_only": (.485, (.49, .505), .44, (.54, .205), .42),
    "helmet_only2": (.49, (.505, .505), .44, (.60, .19), .42), "nothing": (.49, (.495, .50), .445, (.575, .135), .42),
}
# Colour of the light (blue, green, red), light from the right, and how far shadows fall to the right and to the camera
LIGHT = {"source-eabef86b2": ((.98, .99, 1.0), .25, .05, .18), "source-53cbca61c": ((.82, .89, .96), .5, -.45, .12),
         "source-28a15e2e2": ((.93, .97, 1.0), .15, .12, .16), "source-223442b1e": ((1.0, .98, .94), .0, .0, .28),
         "source-565c1ab59": ((.86, .91, .96), .15, .10, .16)}
# For each person who stood in the hall, from left to right: where to copy empty floor from (pixels of the photo)
# and, where a box would cut into a machine, the outline of the person
COPY = {
    "source-eabef86b2": [(18, 30), (-20, 2), (39, 44), (14, 0), (105, -6), (57, 27), (40, -20, [(344, 478), (352, 466), (364, 474), (364, 488),
                         (370, 500), (371, 548), (363, 579), (356, 581), (343, 562), (336, 545), (327, 520), (327, 498), (342, 488)]), (-37, 11)],
    "source-53cbca61c": [(22, 0), (-40, 0), (44, -32), (-36, 6), (32, 0), (-27, 0), (-62, 8), (-42, 8), (-32, 0), (36, 3), (-34, 0)],
    "source-28a15e2e2": [(30, 0), (-48, -3), (-21, 0), (120, 0, [(600, 299), (604, 296), (612, 298), (613, 306), (618, 313), (620, 320),
                         (613, 334), (604, 334), (597, 322), (595, 312)]), (-48, 6)],
    "source-223442b1e": [(88, 0, [(545, 522), (549, 512), (558, 510), (566, 514), (566, 524), (573, 531), (575, 570), (575, 578), (546, 580), (543, 590),
                         (538, 602), (524, 603), (521, 592), (526, 574), (540, 568), (531, 556), (534, 551), (546, 557), (549, 545), (549, 532)]), (30, 0),
                         (24, -2, [(657, 338), (668, 338), (673, 352), (655, 352)]), (14, 0), (-24, 4), (-32, 4), (-38, 2), (-50, 0), (-30, 4)],
    "source-565c1ab59": [(64, 0), (78, 0), (-62, 5), (-46, 0, [(999, 126), (1012, 126), (1019, 140), (1019, 160), (999, 160), (996, 140)]), (-48, 0)],
}

# Each clip: hall photo, horizon height, zones, people with their path [(second, x, y), ...].
# x and y are where the feet are, as fractions of the picture.
CLIPS = {
    "camera1_walkway": {
        "photo": "source-eabef86b2", "horizon": 0.16,
        "zones": [Zone("Walkway", [(0.44, 0.83), (0.60, 0.74), (0.99, 0.76), (0.99, 0.98), (0.42, 0.98)], ("helmet",))],
        "people": [("helmet_only", [(0, 0.93, 0.95), (14, 0.50, 0.93)]),
                   ("nothing", [(2, 0.97, 0.80), (12, 0.66, 0.82)])],
    },
    "camera2_assembly": {
        "photo": "source-53cbca61c", "horizon": 0.33,
        "zones": [Zone("Assembly", [(0.22, 0.62), (0.52, 0.62), (0.78, 0.97), (0.22, 0.97)], ("helmet", "vest"))],
        "people": [("full_red", [(0, 0.60, 0.94), (14, 0.48, 0.90)]),
                   ("helmet_only2", [(1, 0.10, 0.90), (12, 0.40, 0.88)])],
        "in_front": [(0, 504), (41, 506), (154, 493), (171, 527), (177, 618), (142, 640), (0, 640)],  # a machine that hides the legs
    },
    "camera3_robot": {
        "photo": "source-28a15e2e2", "horizon": 0.16,
        "zones": [Zone("Robot cell", [(0.43, 0.48), (0.53, 0.48), (0.69, 0.73), (0.62, 0.93), (0.44, 0.95)], ("helmet",), True),
                  Zone("Walkway", [(0.02, 0.64), (0.42, 0.64), (0.42, 0.97), (0.02, 0.97)], ("helmet",))],
        "people": [("full_yellow", [(0, 0.08, 0.90), (6, 0.36, 0.88), (9, 0.49, 0.86), (11, 0.49, 0.86), (14, 0.36, 0.90)]),
                   ("full_coffee", [(0, 0.28, 0.80), (14, 0.12, 0.78)])],
        "robot_arm": (0.57, 0.66),
    },
    "camera4_aisle": {
        "photo": "source-223442b1e", "horizon": 0.35,
        "zones": [Zone("Walkway", [(0.30, 0.97), (0.46, 0.62), (0.62, 0.62), (0.75, 0.97)], ("helmet",))],
        "people": [("full_coffee", [(0, 0.56, 0.95), (14, 0.53, 0.80)])],
        "covered_from": 9,  # something blocks the lens at this second
    },
}

# The robot: (second, direction, lean of the upper arm, slope of the forearm), with short stops at both pallets
PICK, PLACE, LOW, HIGH = -.80, -2.23, (.367, .977), (.07, .576)
MOVES = [(0, PICK, *LOW), (.5, PICK, *LOW), (1.1, PICK, *HIGH), (2.4, PLACE, *HIGH), (3, PLACE, *LOW),
         (3.7, PLACE, *LOW), (4.3, PLACE, *HIGH), (5.6, PICK, *HIGH), (6.2, PICK, *LOW), (7, PICK, *LOW)]
ORANGE, DARK, STEEL, RUBBER = (.11, .33, .76), (.14, .135, .13), (.58, .56, .54), (.075, .075, .075)
CARTON, WOOD = np.array((.33, .45, .58)), (.36, .50, .64)
LAMPS = np.array([(x, y, 9) for x in (-5, 1, 7) for y in (-4, 2, 8)])
SCALE, FOCAL, TILT = 113, 620, np.radians(24)  # pixels per metre at the robot, zoom and downward view of the camera
WINDOW = 290, 110, 520, 480                    # the part of the picture that the robot and its shadow need
CORNERS = 1.02 - .09 * np.float32(np.linspace(-1, 1, W)[None, :, None] ** 2 + np.linspace(-1, 1, H)[:, None, None] ** 2)


def soften(image, size):
    return cv2.GaussianBlur(image, (0, 0), size).reshape(*image.shape[:2], -1)


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def photo_path(name):
    return next(PHOTOS.glob(f"*/{name}*.jpg"))


def boxes_of(path, number):
    """True boxes (centre x, centre y, width, height) of one class: 0 = person, 5 = forklift."""
    label = Path(str(path).replace("images", "labels")).with_suffix(".txt")
    rows = [list(map(float, line.split())) for line in label.read_text().splitlines()]
    return sorted([r[1:] for r in rows if r[0] == number])


def cut_out_people():
    """Save each person as a picture with a transparent background."""
    CUTS.mkdir(parents=True, exist_ok=True)
    missing = {n: p for n, p in PEOPLE.items() if not (CUTS / f"{n}.png").exists()}
    if not missing:
        return
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    net = YOLO("yolo26s-seg.pt")
    for name, (photo, index, *_) in missing.items():
        path = photo_path(photo)
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        tall = [b for b in boxes_of(path, 0) if b[3] > 0.4]
        cx, cy, bw, bh = tall[index]
        result = net.predict(image, device="cpu", classes=[0], retina_masks=True, verbose=False)[0]
        centres = result.boxes.xywhn.cpu().numpy()
        best = int(np.argmin(np.abs(centres[:, 0] - cx) + np.abs(centres[:, 3] - bh)))
        mask = (result.masks.data[best].cpu().numpy() * 255).astype(np.uint8)
        mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (3, 3), 0)
        ys, xs = np.where(mask > 128)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        cv2.imwrite(str(CUTS / f"{name}.png"), np.dstack([image, mask])[box])


def clean_background(name):
    """The hall photo without the small people who stand in it: each one is covered with a copy of the floor nearby."""
    path = photo_path(name)
    image = cv2.imread(str(path)).astype(np.float32)
    h, w = image.shape[:2]
    for (cx, cy, bw, bh), (dx, dy, *outline) in zip(boxes_of(path, 0), COPY[name]):
        mask = np.zeros((h, w), np.float32)
        x1, y1, x2, y2 = int((cx - bw / 2) * w) - 3, int((cy - bh / 2) * h) - 4, int((cx + bw / 2) * w) + 3, int((cy + bh / 2) * h) + 4
        shape = [np.int32(outline[0] if outline else [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])]
        cv2.polylines(cv2.fillPoly(mask, shape, 1), shape, True, 1, 4 if outline else 1)
        copy = cv2.warpAffine(image, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
        gap = image - copy  # the copy takes over the light around the hole
        alike = ((cv2.dilate(mask, np.ones((13, 13))) > mask) & (np.abs(gap).max(2) < 30)).astype(np.float32)[:, :, None]
        soft = soften(mask, 1.5)
        image = np.clip(image * (1 - soft) + (copy + soften(gap * alike, 14) / (soften(alike, 14) + .02)) * soft, 0, 255)
    return cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)


def load_person(name, hall, blur=False, height=400):
    """The cut-out in the light of this hall, colours already multiplied by the mask: [whole, body, straight leg, lifted leg]."""
    photo = cv2.imread(str(CUTS / f"{name}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    h, w = photo.shape[:2]
    colour, mask = photo[:, :, :3], photo[:, :, 3:] / 255
    shrink = lambda n: cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))).reshape(h, w, 1)
    spread = lambda a, size: soften(colour * a, size) / (soften(a, size) + 1e-3)
    # The rim still shows the old background: fill it with colour from inside and cut off a pixel or two.
    sure = (shrink(h // 130) > .9).astype(np.float32)
    colour = np.where(sure > 0, colour, spread(sure, h / 160))
    mask = shrink(max(h // 220, 1))
    x, y = np.meshgrid((np.arange(w) + .5) / w, 1 - (np.arange(h) + .5) / h)
    if blur:  # nobody can be recognised in the video that the app shows
        face = np.clip(3 - 2.4 * np.hypot((y - .865) / .055, (x - .5) / .30), 0, 1)[:, :, None].astype(np.float32)
        colour = colour * (1 - face) + spread(mask, w / 22) * face
    tone, side, *_ = LIGHT[hall]
    right = -cv2.Sobel(soften(mask, h / 40), cv2.CV_32F, 1, 0) * h / 320  # edges that face right
    shade = (.86 + .20 * y) * np.clip(1 + side * right, .7, 1.35)        # the light comes from above, so legs are darker
    parts = [np.dstack([np.clip(colour * shade[:, :, None] * tone, 0, 255) * mask, mask]).astype(np.float32)]
    if name in LEGS:
        middle, (top, bottom), _, (_, lift_y), hip = LEGS[name]
        hands = (np.abs(x - middle) > .31) & (y > .345)
        leg, line = ~hands & (y < hip + .03), bottom + (top - bottom) * y / hip
        for area in (y > hip) | hands, leg & (x < line + .06 * np.clip((y - .36) / .06, 0, 1)), leg & (x > line) & (y > lift_y - .005):
            parts.append(parts[0] * soften(area.astype(np.float32), h / 300))
    return name, [cv2.resize(p, (round(w * height / h), height), interpolation=cv2.INTER_AREA) for p in parts]


def position(path, t):
    """Feet position at second t, or None before the person appears."""
    if t < path[0][0]:
        return None
    times, xs, ys = zip(*path)
    return float(np.interp(t, times, xs)), float(np.interp(t, times, ys))


def person_height(y, horizon):
    """People lower in the picture are nearer, so they are larger."""
    return (y - horizon) * H * 0.62


class Walk:
    """Plans the footprints, so that a foot on the floor never slides and nobody walks on the spot."""

    def __init__(self, path, horizon):
        self.times = np.arange(path[0][0], SECONDS + 2, 1 / 48)
        self.x, self.y = np.array([position(path, t) for t in self.times]).T * [[W], [H]]
        # A metre away from the camera covers fewer pixels than a metre to the side.
        speed = np.hypot(np.gradient(self.x), 2.5 * np.gradient(self.y)) * 48 / person_height(self.y / H, horizon)
        self.steps = np.cumsum(speed / (.05 + .3 * speed) / 48 + 1e-7)  # slow people take shorter steps

    def pose(self, t, half=.24):
        """Body, both feet (x, y, how far lifted) in pixels, and the weight on the right foot (-1 to 1). A step takes 2 * half seconds."""
        at = lambda step: np.array([np.interp(step, self.steps, self.x), np.interp(step, self.steps, self.y)])
        step, feet = np.interp(t, self.times, self.steps), []
        for side in (0, 1):
            n = np.floor(np.interp(t + half, self.times, self.steps) - .5)
            n -= (n - side) % 2  # the last step that this foot began
            u = np.clip((t - np.interp(n + .5, self.steps, self.times)) / half / 2 + .5, 0, 1) if n >= 0 else 1
            feet.append((*(at(n - .5) * (1 - smooth(u)) + at(n + 1.5) * smooth(u)), np.sin(np.pi * u)))
        return at(step - .095 * np.sin(2 * np.pi * step)), feet, np.sin(np.pi * step)  # the body moves most during a step


def draw_person(frame, person, hall, foot, height, feet=None, weight=0):
    """Draw a person at `foot` (pixels) with a shadow. Without `feet` the photo stays as it is."""
    name, parts = person
    tall, wide = parts[0].shape[:2]
    left, top, w, h = int(foot[0] - .55 * height), int(foot[1] - 1.05 * height), int(1.1 * height), int(1.45 * height)
    x, y = np.meshgrid((np.arange(w) + left - foot[0]) / height, (foot[1] - np.arange(h) - top) / height)  # in body heights
    take = lambda part, x, y: cv2.remap(part, np.float32(x * tall + wide / 2 - .5), np.float32((1 - y) * tall - .5), cv2.INTER_LINEAR)
    if feet is None:
        layer = take(parts[0], x, y)
        marks = [(np.average(np.arange(w), weights=(layer[:, :, 3] * (y > 0) * (y < .04)).sum(0)), foot[1] - top, 0)]
    else:
        middle, _, stand_x, (lift_x, lift_y), hip = LEGS[name]
        middle, stand_x, lift_x = ((v - .5) * wide / tall for v in (middle, stand_x, lift_x))

        def leg(part, flip, from_x, from_y, to_x, to_y):
            """Swing a leg from the hip and make it longer or shorter, so that the shoe comes to the wanted place."""
            px, to_x = (2 * middle - x, 2 * middle - to_x) if flip else (x, to_x)
            ankle, change = from_y + .07, to_y - from_y
            stretch = change / (hip - ankle)
            py = np.where(y < ankle + change, y - change, (y - stretch * hip) / (1 - stretch))  # a shoe keeps its shape
            return take(part, px - (to_x - from_x) * np.clip((hip - py) / (hip - ankle), 0, 1) ** 1.2, py)

        layer, marks = np.zeros((h, w, 4), np.float32), []
        for side, (fx, fy, up) in sorted(enumerate(feet), key=lambda f: -f[1][2]):  # the lifted leg is behind
            fx += (middle + (-.056, .056)[side]) * height
            to, bent = ((fx - foot[0]) / height, (foot[1] - fy) / height + .075 * up + .008 * side), np.clip(up * 2.5 - .5, 0, 1)
            new = leg(parts[2], side == 1, stand_x, 0, *to) * (1 - bent)
            if bent:
                new += leg(parts[3], side == 0, lift_x, lift_y, *to) * bent * (.85, .85, .85, 1)
            layer = new + layer * (1 - new[:, :, 3:])
            marks.append((fx - left, fy - top, up))
        new = take(parts[1], x - .008 * weight * np.maximum(y, 0), y - .006 * abs(weight))
        layer = new + layer * (1 - new[:, :, 3:])
    # A soft shadow that falls like the others in this hall, and a dark one where the shoes touch the floor
    (*_, lean, fall), ground, touch = LIGHT[hall], foot[1] - top, np.zeros((h, w), np.float32)
    fallen = cv2.warpAffine(np.float32(layer[:, :, 3] * np.clip(1 - y, 0, 1) ** 1.3), np.float32([[1, -lean, lean * ground], [0, -fall, ground * (1 + fall)]]), (w, h))
    for fx, fy, up in marks:
        cv2.ellipse(touch, (int(fx), int(fy)), (int(.065 * height), int(.017 * height) + 1), 0, 0, 360, 1 - .7 * up, -1)
    dark = 1 - .42 * soften(fallen, .022 * height) - .50 * soften(touch, .012 * height)
    x1, y1, x2, y2 = max(left, 0), max(top, 0), min(left + w, W), min(top + h, H)
    cut = slice(y1 - top, y2 - top), slice(x1 - left, x2 - left)
    frame[y1:y2, x1:x2] = frame[y1:y2, x1:x2] * dark[cut] * (1 - layer[cut][:, :, 3:]) + layer[cut][:, :, :3]


def solid(link, colour, axis, at, profile, square=2., wide=1., deep=1., sides=40):
    """A body along an axis from a profile [(radius, height), ...]: round (square=2) or like a box (square=20)."""
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False) + .01
    ring = np.stack([np.cos(angle), np.sin(angle)], 1)
    ring /= (np.abs(ring) ** square).sum(1, keepdims=True) ** (1 / square)
    out = np.sign(ring) * np.abs(ring) ** (square - 1) / (wide, deep)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    points, normals, faces, i = [], [], [], np.arange(sides)
    for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
        length = np.hypot(r1 - r0, z1 - z0)
        for u in (places := np.linspace(0, 1, int(length / .06) + 2)):
            here, after = len(points) * sides + i, len(points) * sides + (i + 1) % sides
            if u < places[-1]:
                faces += [np.c_[here, after, here + sides], np.c_[after, after + sides, here + sides]]
            points.append(np.c_[ring * (wide, deep) * (r0 + (r1 - r0) * u), np.full(sides, z0 + (z1 - z0) * u)])
            normals.append(np.c_[out * (z1 - z0), np.full(sides, r0 - r1)] / length)
    points, normals = (np.roll(np.concatenate(a), "zxy".index(axis), 1) for a in (points, normals))
    worn = 1 + .06 * np.sin((points + at) @ [9, 5, 7]) * np.sin((points + at) @ [-4, 11, 6])
    return np.full(len(points), link), points + at, normals, colour * worn[:, None], np.concatenate(faces)


def robot_parts():
    """Links: 0 stands on the floor, 1 turns, 2 upper arm, 3 forearm, 4 wrist, 5 gripper with a carton."""
    drum = lambda r, half: [(0, -half), (r * .7, -half), (r * .76, -half + .02), (r * .76, -half * .8), (r, -half * .78),
                            (r, half * .78), (r * .76, half * .8), (r * .76, half - .02), (r * .7, half), (0, half)]
    rod = lambda r, start, end: [(0, start), (r, start), (r, end), (0, end)]
    base, sides = (0, 0, 0), (-.37, 0, .37)
    parts = [
        solid(0, (.28, .28, .28), "z", base, [(.45, 0), (.45, .025), (.435, .035), (0, .035)], 9),
        *[solid(0, STEEL, "z", (x, y, 0), rod(.028, .035, .068), sides=12) for x in sides for y in sides if x or y],  # bolts
        solid(0, ORANGE, "z", base, [(.33, .035), (.32, .06), (.27, .18), (.255, .34), (.24, .36), (0, .36)], 4),
        solid(0, DARK, "z", base, rod(.245, .36, .42)), solid(0, DARK, "z", (-.34, .02, 0), rod(.11, .10, .29), 7, .7),
        solid(1, ORANGE, "z", base, [(.28, 0), (.31, .03), (.31, .12), (.27, .17), (0, .17)]),
        solid(1, ORANGE, "z", (.10, 0, 0), [(.25, .10), (.25, .25), (.21, .50), (.17, .56), (0, .56)], 4, 1, .62),
        solid(1, RUBBER, "z", (-.17, .10, 0), rod(.085, .15, .45)), solid(1, RUBBER, "z", (-.17, -.10, 0), rod(.07, .15, .36)),
        solid(1, ORANGE, "y", (.2, 0, .45), drum(.20, .27)), solid(1, DARK, "y", (.2, 0, .45), rod(.12, -.275, .275)),
        solid(2, ORANGE, "z", base, [(.10, -.12), (.17, -.08), (.175, .05), (.15, .2), (.12, .75), (.135, .95), (.10, 1.06), (0, 1.07)], 3.4, 1, .8),
        solid(2, STEEL, "z", (-.19, 0, 0), rod(.03, .5, .86)), solid(2, RUBBER, "z", (-.19, 0, 0), rod(.055, .08, .54)),
        *[solid(2, RUBBER, "z", (.02 + .13 * np.sin(np.pi * z), y, z), rod(.022, -.016, .016), sides=10)
          for y in (-.15, .15) for z in np.linspace(0, .97, 34)],  # ribbed cable hoses
        solid(3, ORANGE, "y", base, drum(.165, .22)), solid(3, DARK, "y", base, rod(.095, -.224, .224)),
        solid(3, ORANGE, "x", (0, 0, .12), [(0, -.27), (.12, -.27), (.155, -.22), (.16, .05), (.13, .20), (.105, .26)], 3.4),
        *[solid(3, RUBBER, "x", (0, y, z), [(0, -.45), (.045, -.45), (.055, -.43), (.055, -.25)]) for y, z in ((-.075, .17), (.075, .17), (0, .06))],
        solid(3, ORANGE, "x", (0, 0, .12), [(.112, .22), (.105, .40), (.085, .90), (.085, .93)], 2.4),
        solid(4, DARK, "y", base, drum(.085, .10)), solid(4, ORANGE, "z", base, [(.07, -.02), (.075, -.10), (.06, -.13)]),
        solid(5, STEEL, "z", base, [(.055, -.13), (.055, -.16), (.085, -.165), (.085, -.19)]),
        solid(5, (.24, .24, .25), "z", base, rod(.125, -.26, -.19)[::-1], 8, 1, 1.7),
        *[solid(5, STEEL, "z", (0, y, 0), rod(.05, -.47, -.25)[::-1], 8, 1, .28) for y in (-.185, .185)],
        solid(5, CARTON, "z", base, rod(.17, -.54, -.30)[::-1], 30),
    ]
    for x, y in ((1.2 * np.cos(a), 1.2 * np.sin(a)) for a in (PICK, PLACE)):  # a pallet with one layer of cartons
        parts += [solid(0, WOOD, "z", (x + i, y, 0), rod(.05, .02, .10), 20, 1, 7.6) for i in (-.33, 0, .33)]
        parts += [solid(0, WOOD, "z", (x, y + j, 0), rod(.38, .10, .125), 20, 1, .125) for j in np.linspace(-.33, .33, 6)]
        parts += [solid(0, CARTON * k, "z", (x + i, y + j, 0), rod(.182, .125, .435), 30)
                  for i, j, k in ((-.19, -.19, 1), (.19, -.19, .93), (-.19, .19, .9), (.19, .19, 1.04))]
    starts = np.cumsum([0] + [len(p[0]) for p in parts])
    return [np.concatenate(a) for a in zip(*(p[:4] for p in parts))] + [np.concatenate([p[4] + s for p, s in zip(parts, starts)]).astype(np.int32)]


def robot_links(t):
    """Place of every link at second t, as 4 x 4 matrices. All joints start and stop together, like on a real robot."""
    t %= MOVES[-1][0]
    (t0, *a), (t1, *b) = next(pair for pair in zip(MOVES, MOVES[1:]) if t <= pair[1][0])
    turn, lean, slope = a + (np.array(b) - a) * smooth(smooth((t - t0) / (t1 - t0)) * .5 + (t - t0) / (t1 - t0) * .5)
    links = [np.eye(4)]
    for move, angle, upright in (((0, 0, .42), turn, True), ((.2, 0, .45), lean, False), ((0, 0, .95), slope - lean, False),
                                 ((.99, 0, .12), -slope, False), ((0, 0, 0), -turn, True)):
        c, s, step = np.cos(angle), np.sin(angle), np.eye(4)
        step[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]] if upright else [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        step[:3, 3] = move
        links.append(links[-1] @ step)
    return np.array(links)


def draw_robot(frame, base, parts, t):
    """Light the robot from the lamps above, let it throw a shadow from each lamp, and draw it three times larger for clean edges."""
    link, points, normals, colours, faces = parts
    move = robot_links(t)[link]
    points = np.einsum("nij,nj->ni", move[:, :3, :3], points) + move[:, :3, 3]
    normals = np.einsum("nij,nj->ni", move[:, :3, :3], normals)
    (left, top, w, h), c, s = WINDOW, np.cos(TILT), np.sin(TILT)
    view = np.array([[1, 0, 0, (base[0] * W - W / 2) / SCALE], [0, s, c, (H / 2 - base[1] * H) / SCALE], [0, -c, s, -FOCAL / SCALE], [0, 0, 0, 1]])
    view[:2] += np.array([[left + w / 2 - W / 2], [H / 2 - top - h / 2]]) / FOCAL * view[2]
    style = cv2.TriangleRasterizeSettings().setShadingType(cv2.RASTERIZE_SHADING_SHADED).setCullingMode(cv2.RASTERIZE_CULLING_NONE)

    def picture(points, colours, zoom):
        colour, depth = np.zeros((h * zoom, w * zoom, 3), np.float32), np.full((h * zoom, w * zoom), 50, np.float32)
        colour, depth = cv2.triangleRasterize(np.float32(points)[:, None], faces[:, None], np.float32(colours)[:, None], colour, depth,
                                              np.float32(view), 2 * np.arctan(h / 2 / FOCAL), .1, 50., style)
        return cv2.resize(np.float32(np.dstack([colour, depth < 49])), (w, h), interpolation=cv2.INTER_AREA)

    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    # What has something else above it gets less light.
    cell, roof = np.clip((points[:, 1::-1] + 2.2) / .05, 0, 89).astype(int), np.zeros((90, 90), np.float32)
    np.maximum.at(roof, tuple(cell.T), points[:, 2])
    open_sky = 1 - .45 * np.clip((cv2.blur(roof, (5, 5))[tuple(cell.T)] - points[:, 2] - .12) / .5, 0, 1)
    eye = unit(np.array([0, -c, s]) * FOCAL / SCALE - points)
    light, shine, shadow = .33 + .15 * normals[:, 2], 0, 0
    for lamp in LAMPS:
        ray = unit(lamp - points)
        light = light + .085 * np.clip((ray * normals).sum(1), 0, 1) * open_sky
        shine = shine + .07 * np.clip((unit(ray + eye) * normals).sum(1), 0, 1) ** 30 * open_sky
        on_floor = points + (points - lamp) * (points[:, 2:] / (lamp[2] - points[:, 2:]))
        shadow = shadow + picture(on_floor, np.ones_like(points), 1)[:, :, 3] / len(LAMPS)
    light *= .75 + .25 * np.clip(points[:, 2] / .35, 0, 1)  # darker near the floor
    robot = picture(points, np.clip(colours * light[:, None] * 1.25 + shine[:, None], 0, 1), 3)
    area = frame[top:top + h, left:left + w]
    area[:] = area * (1 - .6 * soften(shadow, 2.5)) * (1 - robot[:, :, 3:]) + robot[:, :, :3] * 255


def true_events(clip):
    """The answer key: which rule is broken by whom, from when to when."""
    events = []
    forklifts = [((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)
                 for x, y, w, h in boxes_of(photo_path(clip["photo"]), 5)]
    for name, path in clip["people"]:
        close = []
        for f in range(SECONDS * FPS):
            if p := position(path, f / FPS):
                foot_x, foot_y = p[0] * W, p[1] * H
                box = (foot_x, foot_y - person_height(p[1], clip["horizon"]), foot_x, foot_y)
                if near_forklift(Person(box), forklifts):
                    close.append(f / FPS)
        if close:
            events.append({"kind": "forklift", "zone": None, "person": name, "start": close[0], "end": close[-1]})
        _, _, helmet, vest = PEOPLE[name]
        for zone in clip["zones"]:
            times = [f / FPS for f in range(SECONDS * FPS)
                     if (p := position(path, f / FPS)) and inside(p, zone.points)]
            if not times:
                continue
            kinds = [k for k, worn in (("helmet", helmet), ("vest", vest)) if k in zone.needs and not worn]
            if zone.robot:
                kinds.append("robot")
                # The early warning should come during the last seconds before the person enters.
                events.append({"kind": "approach", "zone": None, "person": name, "start": times[0] - LOOK_AHEAD, "end": times[0]})
            events += [{"kind": k, "zone": zone.name, "person": name, "start": times[0], "end": times[-1]} for k in kinds]
    if "covered_from" in clip:
        events.append({"kind": "camera", "zone": "whole camera", "person": "", "start": clip["covered_from"], "end": SECONDS})
    return events


def camera_look(frame, random, softness=.45):
    """One lens and one sensor for everything: bright windows bleed, edges are soft, corners darker, and there is noise."""
    bright = cv2.GaussianBlur(np.maximum(cv2.resize(frame, (W // 8, H // 8), interpolation=cv2.INTER_AREA) - 200, 0), (0, 0), 3)
    frame = cv2.GaussianBlur(frame + .25 * cv2.resize(bright, (W, H)), (0, 0), softness) * CORNERS
    grey, colour = (random.normal(0, s, (H, W, n)).astype(np.float32) for s, n in ((2.4, 1), (1.2, 3)))
    return np.clip(frame + cv2.GaussianBlur(grey + colour, (0, 0), .5) * .6, 0, 255).astype(np.uint8)


def cover_lens(frame, start, t):
    """Something dark slides over the lens. It is so close that its edge is only a blur. At `start` it covers everything."""
    x, y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    edge = 2.1 * np.clip((t - start) / .45 + 1, 0, 1) - .35
    hidden = smooth((edge - (.75 * x + .45 * y + .12 * np.sin(5 * y))) / .5)[:, :, None]
    return frame * (1 - hidden) + cv2.GaussianBlur(frame, (0, 0), 30) * .05 * hidden


def render(clip, fps, blur):
    hall = clip["photo"]
    background, random = clean_background(hall), np.random.default_rng(0)
    people = [(path, load_person(name, hall, blur), Walk(path, clip["horizon"])) for name, path in clip["people"]]
    parts = robot_parts() if "robot_arm" in clip else None
    front = soften(cv2.fillPoly(np.zeros((H, W), np.float32), [np.int32(clip["in_front"])], 1), 1) if "in_front" in clip else 0
    for f in range(SECONDS * fps):
        t, frame = f / fps, background.copy()
        if parts:
            draw_robot(frame, clip["robot_arm"], parts, t)
        here = [(p[1], person, walk.pose(t)) for path, person, walk in people if (p := position(path, t))]
        for y, person, (foot, feet, weight) in sorted(here, key=lambda h: h[0]):
            draw_person(frame, person, hall, foot, person_height(y, clip["horizon"]), feet, weight)
        frame = frame * (1 - front) + background * front
        if "covered_from" in clip:
            frame = cover_lens(frame, clip["covered_from"], t)
        yield camera_look(np.float32(frame), random)


def tricky_photos():
    """Two photos that a simple helmet detector gets wrong. A photo is a little sharper than a video."""
    name, random = "source-565c1ab59", np.random.default_rng(0)
    hall = clean_background(name)
    person = lambda who: load_person(who, name)
    helmet = person("helmet_only")[1][0]
    helmet = helmet[:42, int(helmet.shape[1] * .26):int(helmet.shape[1] * .77)]

    in_hand = hall.copy()
    draw_person(in_hand, person("full_red"), name, (560, 540), 330)
    draw_person(in_hand, person("nothing"), name, (330, 590), 400)
    turn = cv2.getRotationMatrix2D((helmet.shape[1] / 2, 0), -12, 1.15)  # the helmet hangs in front of the hand
    turn[:, 2] += (254 - helmet.shape[1] / 2, 376)
    held = cv2.warpAffine(helmet, turn, (W, H))
    in_hand = in_hand * (1 - held[:, :, 3:]) + held[:, :, :3] * .9
    cv2.imwrite(str(OUT / "photo_helmet_in_hand.jpg"), camera_look(np.float32(in_hand), random, .3))

    hidden = hall.copy()
    draw_person(hidden, person("vest_only"), name, (330, 590), 400)
    hidden[275:310, 288:386] *= np.linspace(.6, 1, 35)[:, None, None]  # shadow of the board
    crate = cv2.imread(str(photo_path("source-28a15e2e2")))            # a hanging board, made of the wood of a real crate
    corners = np.float32([(1038, 621), (1134, 669), (1032, 742), (937, 679)])
    wood = cv2.warpPerspective(crate, cv2.getPerspectiveTransform(corners, np.float32([(0, 0), (230, 0), (230, 125), (0, 125)])), (230, 125), flags=cv2.INTER_CUBIC)
    hidden[150:275, 215:445] = wood * np.linspace(.95, .72, 125)[:, None, None]
    hidden[270:275, 215:445] *= .55
    hidden[150:153, 215:445] *= 1.15
    for x in (240, 420):
        for y in range(0, 156, 7):  # chain links, seen from the front and from the side in turns
            cv2.ellipse(hidden, (x, y), (3 if y % 2 else 1, 5), 0, 0, 360, (70, 72, 74), 1, cv2.LINE_AA)
    draw_person(hidden, person("full_yellow"), name, (560, 540), 330)
    cv2.imwrite(str(OUT / "photo_hidden_head.jpg"), camera_look(np.float32(hidden), random, .3))


def wall_video():
    """The smooth video for the app: four cameras in one picture, so that they can never drift apart."""
    SHOW.mkdir(exist_ok=True)
    # H.264 plays in every browser. A key frame twice per second makes jumping quick.
    writer = imageio_ffmpeg.write_frames(str(SHOW / "cameras.mp4"), (2 * W, 2 * H), fps=SHOW_FPS, codec="libx264", pix_fmt_in="bgr24",
                                         macro_block_size=8, output_params=["-crf", "27", "-g", "12", "-movflags", "+faststart"])
    writer.send(None)
    for one, two, three, four in zip(*(render(clip, SHOW_FPS, blur=True) for clip in CLIPS.values())):
        writer.send(np.vstack([np.hstack([one, two]), np.hstack([three, four])]).tobytes())
    writer.close()


def main():
    cut_out_people()
    OUT.mkdir(exist_ok=True)
    tricky_photos()
    answers = {}
    for name, clip in CLIPS.items():
        video = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for frame in render(clip, FPS, blur=False):
            video.write(frame)
        video.release()
        zones = [{"name": z.name, "points": z.points, "needs": z.needs, "robot": z.robot} for z in clip["zones"]]
        answers[name] = {"horizon": clip["horizon"], "zones": zones, "true_events": true_events(clip)}
        print(name, os.path.getsize(OUT / f"{name}.mp4") // 1024, "KB", answers[name]["true_events"])
    (OUT / "clips.json").write_text(json.dumps(answers, indent=2))
    wall_video()


if __name__ == "__main__":
    main()
