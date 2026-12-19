"""Make the synthetic camera clips and their answer key.

People are cut out of validation photos (the model never trained on them) and moved along a
planned path over a photo of a hall. Because we plan the path, we know the true events.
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
    """The hall photo without the small people who stand in it."""
    path = photo_path(name)
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for cx, cy, bw, bh in boxes_of(path, 0):
        cv2.rectangle(mask, (int((cx - bw * .65) * w), int((cy - bh * .56) * h)),
                      (int((cx + bw * .65) * w), int((cy + bh * .56) * h)), 255, -1)
    return cv2.resize(cv2.inpaint(image, mask, 7, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_AREA)


def paste(frame, cutout, foot, height, tilt=0.0):
    """Draw a person with the feet at `foot` (pixels), with a soft shadow."""
    scale = height / cutout.shape[0]
    person = cv2.resize(cutout, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ph, pw = person.shape[:2]
    turn = cv2.getRotationMatrix2D((pw / 2, ph), tilt, 1)
    person = cv2.warpAffine(person, turn, (pw, ph))
    shadow = frame.copy()
    cv2.ellipse(shadow, (int(foot[0]), int(foot[1]) - 2), (int(pw * .42), int(ph * .03)), 0, 0, 360, (25, 25, 25), -1)
    frame[:] = cv2.addWeighted(cv2.GaussianBlur(shadow, (9, 9), 0), 0.45, frame, 0.55, 0)
    left, top = int(foot[0] - pw / 2), int(foot[1] - ph)
    x1, y1, x2, y2 = max(left, 0), max(top, 0), min(left + pw, W), min(top + ph, H)
    if x1 >= x2 or y1 >= y2:
        return
    part = person[y1 - top:y2 - top, x1 - left:x2 - left].astype(np.float32)
    alpha = part[:, :, 3:] / 255
    frame[y1:y2, x1:x2] = part[:, :, :3] * alpha + frame[y1:y2, x1:x2] * (1 - alpha)


def walk(cutout, t):
    """Lift the left and the right foot in turn, so that a still photo seems to walk."""
    hip = int(cutout.shape[0] * 0.52)
    legs = cutout[hip:]
    height, width = legs.shape[:2]
    swing = np.sin(t * 2 * np.pi * 0.9)
    right = np.clip((np.linspace(0, 1, width) - 0.3) / 0.4, 0, 1)  # 0 = left leg, 1 = right leg, soft change in between
    lift = 0.12 * (max(swing, 0) * (1 - right) + max(-swing, 0) * right)
    map_y = np.arange(height)[:, None] / (1 - lift)                # a lifted leg gets a little shorter from the hip down
    map_x = np.tile(np.arange(width), (height, 1))
    out = cutout.copy()
    out[hip:] = cv2.remap(legs, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out


def hide_face(cutout):
    h, w = cutout.shape[:2]
    part = cutout[int(h * .05):int(h * .18), int(w * .2):int(w * .8), :3]
    part[:] = cv2.GaussianBlur(part, (0, 0), w / 22)
    return cutout


def draw_robot(frame, base, t):
    """A simple drawn robot arm that swings."""
    bx, by = int(base[0] * W), int(base[1] * H)
    a = -1.9 + 0.5 * np.sin(t * 1.6)
    b = a + 1.2 + 0.4 * np.sin(t * 2.1)
    elbow = (int(bx + 95 * np.cos(a)), int(by - 25 + 95 * np.sin(a)))
    hand = (int(elbow[0] + 80 * np.cos(b)), int(elbow[1] + 80 * np.sin(b)))
    cv2.ellipse(frame, (bx, by), (44, 15), 0, 0, 360, (45, 45, 45), -1)
    cv2.rectangle(frame, (bx - 19, by - 32), (bx + 19, by), (60, 60, 60), -1)
    for p, q, thick in (((bx, by - 30), elbow, 22), (elbow, hand, 15)):
        cv2.line(frame, p, q, (10, 70, 150), thick + 4, cv2.LINE_AA)
        cv2.line(frame, p, q, (20, 125, 240), thick, cv2.LINE_AA)
    for p in ((bx, by - 30), elbow, hand):
        cv2.circle(frame, p, 10, (50, 50, 50), -1, cv2.LINE_AA)


def position(path, t):
    """Feet position at second t, or None before the person appears."""
    if t < path[0][0]:
        return None
    times, xs, ys = zip(*path)
    return float(np.interp(t, times, xs)), float(np.interp(t, times, ys))


def person_height(y, horizon):
    """People lower in the picture are nearer, so they are larger."""
    return (y - horizon) * H * 0.62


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


def render(clip, fps, blur):
    background = clean_background(clip["photo"])
    noise = np.random.default_rng(0)
    cutouts = {n: cv2.imread(str(CUTS / f"{n}.png"), cv2.IMREAD_UNCHANGED) for n, _ in clip["people"]}
    if blur:
        cutouts = {n: hide_face(c) for n, c in cutouts.items()}
    for f in range(SECONDS * fps):
        t, frame = f / fps, background.copy()
        if "robot_arm" in clip:
            draw_robot(frame, clip["robot_arm"], t)
        spots = [(p[1], p[0], n) for n, path in clip["people"] if (p := position(path, t))]
        for y, x, name in sorted(spots):
            step = np.sin(t * 2 * np.pi * 0.9)
            paste(frame, walk(cutouts[name], t), (x * W, y * H - 2 * abs(step)), person_height(y, clip["horizon"]), step)
        if t >= clip.get("covered_from", 1e9):
            frame = (frame * 0.05).astype(np.uint8)
        grain = noise.normal(0, 2.5, frame.shape)
        yield np.clip(frame + grain, 0, 255).astype(np.uint8)


def tricky_photos():
    """Two photos that a simple helmet detector gets wrong."""
    hall, cut = clean_background("source-565c1ab59"), lambda n: cv2.imread(str(CUTS / f"{n}.png"), cv2.IMREAD_UNCHANGED)
    helmet = cut("helmet_only")
    helmet = helmet[: int(helmet.shape[0] * 0.105), int(helmet.shape[1] * 0.28):int(helmet.shape[1] * 0.75)]

    in_hand = hall.copy()
    paste(in_hand, cut("full_red"), (560, 540), 330)
    paste(in_hand, cut("nothing"), (330, 590), 400)
    paste(in_hand, helmet, (262, 425), 50)
    cv2.imwrite(str(OUT / "photo_helmet_in_hand.jpg"), in_hand)

    hidden = hall.copy()
    paste(hidden, cut("vest_only"), (330, 590), 400)
    cv2.rectangle(hidden, (215, 150), (445, 275), (70, 100, 130), -1)   # a hanging wooden board
    cv2.rectangle(hidden, (215, 150), (445, 275), (40, 60, 80), 3)
    for x in (235, 425):
        cv2.line(hidden, (x, 0), (x, 150), (60, 60, 60), 3)
    paste(hidden, cut("full_yellow"), (560, 540), 330)
    cv2.imwrite(str(OUT / "photo_hidden_head.jpg"), hidden)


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
