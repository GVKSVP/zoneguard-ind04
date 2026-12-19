"""Measure the model honestly. Every number is saved in the results folder.

python evaluate.py compare      compare all trained models on the VALIDATION photos
python evaluate.py parity       check that the ONNX file answers like the original model
python evaluate.py thresholds   choose the lowest accepted scores on the VALIDATION photos
python evaluate.py test         measure once on the unseen TEST photos
python evaluate.py clips        compare alerts with the answer key of the synthetic clips
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from detector import MODEL, NAMES, THRESHOLDS, Detector, letterbox
from monitor import CameraMonitor, blur_faces, camera_problem
from rules import MISSING, UNCLEAR, WEARING, Detection, Zone, judge_gear
from tracker import overlap

DATA = Path("data/ppe")
RESULTS = Path("results")
GEAR = ("helmet", "vest")


def load_part(part):
    """Yield (name, picture, true boxes) for each photo."""
    for path in sorted((DATA / "images" / part).glob("*.jpg")):
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        truth = []
        for line in (DATA / "labels" / part / f"{path.stem}.txt").read_text().splitlines():
            c, cx, cy, bw, bh = map(float, line.split())
            truth.append(Detection(NAMES[int(c)], 1.0, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                                        (cx + bw / 2) * w, (cy + bh / 2) * h)))
        yield path.stem, image, truth


def match_class(samples, label):
    """Sort all boxes of one class by score and mark each as right (1) or wrong (0)."""
    rows, total = [], 0
    for found, truth in samples:
        real = [t.box for t in truth if t.label == label]
        total += len(real)
        taken = set()
        for d in sorted((d for d in found if d.label == label), key=lambda d: -d.score):
            free = [(overlap(d.box, box), i) for i, box in enumerate(real) if i not in taken]
            best, i = max(free, default=(0, None))
            if best >= 0.5:
                taken.add(i)
            rows.append((d.score, int(best >= 0.5)))
    rows.sort(reverse=True)
    return np.array(rows, float).reshape(-1, 2), total


def curves(rows, total):
    right = np.cumsum(rows[:, 1])
    return right / np.arange(1, len(rows) + 1), right / total  # precision, recall


def average_precision(rows, total):
    """AP50: the area under the precision-recall curve."""
    if not len(rows):
        return 0.0
    precision, recall = curves(rows, total)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))


def tune(model):
    """Choose thresholds for one model on the validation photos. Returns (thresholds, results)."""
    detector = Detector({n: 0.01 for n in NAMES}, model)
    samples = [(detector.detect(image)[0], truth) for _, image, truth in load_part("val")]
    chosen, report = {}, {}
    for label in NAMES:
        rows, total = match_class(samples, label)
        precision, recall = curves(rows, total)
        # A missed violation is worse than a false alarm, so recall counts double for them.
        beta2 = 4 if label.startswith("no_") else 1
        score = (1 + beta2) * precision * recall / np.maximum(beta2 * precision + recall, 1e-9)
        best = int(score.argmax())
        chosen[label] = round(float(rows[best, 0]), 3)
        report[label] = {"precision": float(precision[best]), "recall": float(recall[best]),
                         "ap50": average_precision(rows, total), "boxes": total}
    rows = [row for found, truth in samples
            for row in compare_people([d for d in found if d.score >= chosen[d.label]], truth)]
    return chosen, {"thresholds": chosen, "per_class": report, "violations": count_violations(rows),
                    "map50": float(np.mean([r["ap50"] for r in report.values()]))}


def choose_thresholds():
    chosen, results = tune(MODEL)
    THRESHOLDS.write_text(json.dumps(chosen, indent=2))
    save("validation", results)


def compare():
    save("model_choice", {m.stem: tune(m)[1] for m in sorted(MODEL.parent.glob("ppe_*.onnx"))})


def compare_people(found, truth):
    """Pair each true person with the model's person. Yields (kind, true answer, model answer, true person)."""
    real, guess = judge_gear(truth), judge_gear(found)
    pairs = sorted(((overlap(r.box, g.box), i, j) for i, r in enumerate(real) for j, g in enumerate(guess)), reverse=True)
    partner, used = {}, set()
    for score, i, j in pairs:
        if score >= 0.5 and i not in partner and j not in used:
            partner[i] = j
            used.add(j)
    for i, r in enumerate(real):
        for kind in GEAR:
            answer = getattr(guess[partner[i]], kind) if i in partner else "person not found"
            yield kind, getattr(r, kind), answer, r
    for j, g in enumerate(guess):
        if j not in used:
            for kind in GEAR:
                yield kind, "no such person", getattr(g, kind), g


def count_violations(rows):
    """Turn (kind, truth, answer) rows into the numbers that matter for safety."""
    out = {}
    for kind in GEAR:
        mine = [(t, a) for k, t, a, *_ in rows if k == kind]
        bad = [a for t, a in mine if t == MISSING]
        good = [a for t, a in mine if t == WEARING]
        alarms = sum(a == MISSING for _, a in mine)
        judged = [a for t, a in mine if t in (MISSING, WEARING) and a != "person not found"]
        out[kind] = {
            "people_without": len(bad), "caught": bad.count(MISSING),
            "missed_called_wearing": bad.count(WEARING), "missed_cant_tell": bad.count(UNCLEAR),
            "missed_person_not_found": bad.count("person not found"),
            "people_wearing": len(good), "false_alarms_on_wearers": good.count(MISSING),
            "false_alarms_other": alarms - bad.count(MISSING) - good.count(MISSING),
            "cant_tell": judged.count(UNCLEAR), "judged_people": len(judged),
        }
    return out


def parity(weights="runs/ppe_s960/weights/best.pt", photos=50):
    """Compare the original PyTorch model with the ONNX file on the same prepared pictures."""
    import torch
    from ultralytics import YOLO
    onnx = Detector({n: 0.25 for n in NAMES})
    original = YOLO(weights).model.eval()
    original.end2end = True
    pairs, total, gaps = 0, 0, []
    for n, (_, image, _) in enumerate(load_part("val")):
        if n == photos:
            break
        canvas = letterbox(image, onnx.size)[0]
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        with torch.no_grad():
            rows_a = original(torch.from_numpy(tensor))[0][0].numpy()
        rows_b = onnx.session.run(None, {onnx.input: tensor})[0][0]
        a, b = ([r for r in rows.tolist() if r[4] >= 0.25] for rows in (rows_a, rows_b))
        total += max(len(a), len(b))
        for x in a:
            same = [abs(x[4] - y[4]) for y in b if x[5] == y[5] and overlap(x[:4], y[:4]) > 0.95]
            if same:
                pairs += 1
                gaps.append(min(same))
    save("parity", {"photos": photos, "boxes": total, "same_boxes": pairs, "largest_score_difference": max(gaps)})


def is_partly_hidden(box, others):
    area = (box[2] - box[0]) * (box[3] - box[1])
    for o in others:
        w, h = min(box[2], o[2]) - max(box[0], o[0]), min(box[3], o[3]) - max(box[1], o[1])
        if o != box and w > 0 and h > 0 and w * h / area > 0.3:
            return True
    return False


def test():
    thresholds = json.loads(THRESHOLDS.read_text())
    loose = Detector({n: 0.01 for n in NAMES})
    strict = lambda found: [d for d in found if d.score >= thresholds[d.label]]
    photos = list(load_part("test"))
    samples = [(loose.detect(image)[0], truth) for _, image, truth in photos]

    per_class = {}
    for label in NAMES:
        rows, total = match_class(samples, label)
        kept = rows[rows[:, 0] >= thresholds[label]]
        per_class[label] = {"boxes": total, "precision": float(kept[:, 1].mean()) if len(kept) else 0.0,
                            "recall": float(kept[:, 1].sum() / total), "ap50": average_precision(rows, total)}

    everyone, hard, mistakes = [], {}, []
    for (name, image, truth), (found, _) in zip(photos, samples):
        rows = list(compare_people(strict(found), truth))
        everyone += rows
        people = [t.box for t in truth if t.label == "person"]
        small = cv2.cvtColor(cv2.resize(image, (320, 214)), cv2.COLOR_BGR2GRAY)
        if len(people) >= 5:
            hard.setdefault("crowded (5 or more people)", []).extend(rows)
        if small.mean() < 80:
            hard.setdefault("dark photo", []).extend(rows)
        for row in rows:
            box, height = row[3].box, image.shape[0]
            if (box[3] - box[1]) / height < 0.15:
                hard.setdefault("far away (under 15% of picture height)", []).append(row)
            if is_partly_hidden(box, people):
                hard.setdefault("partly hidden by another person", []).append(row)
            if (row[1], row[2]) in ((MISSING, WEARING), (WEARING, MISSING), (MISSING, "person not found")):
                mistakes.append((name, image, row))
    # There are few dark or blurred photos, so make every test photo dark or blurred as well.
    effects = {"all photos made dark (25% light)": lambda im: (im * 0.25).astype(np.uint8),
               "all photos blurred": lambda im: cv2.GaussianBlur(im, (0, 0), max(im.shape) / 320)}
    for title, effect in effects.items():
        hard[title] = [row for _, image, truth in photos
                       for row in compare_people(strict(loose.detect(effect(image))[0]), truth)]

    save("test", {
        "photos": len(photos), "thresholds": thresholds, "per_class": per_class,
        "map50": float(np.mean([r["ap50"] for r in per_class.values()])),
        "violations": count_violations(everyone),
        "hard": {title: count_violations(rows) for title, rows in hard.items()},
    })
    save_mistakes(mistakes, {name: truth for name, _, truth in photos})


def save_mistakes(mistakes, truths):
    """Cut out every wrong answer, so that a human can look at it."""
    folder = RESULTS / "mistakes"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.jpg"):
        old.unlink()
    listing = []
    for n, (name, image, (kind, truth, answer, person)) in enumerate(mistakes):
        x1, y1, x2, y2 = person.box
        pad = 0.25 * (y2 - y1)
        blur_faces(image, judge_gear(truths[name]))
        crop = image[int(max(y1 - pad, 0)):int(y2 + pad), int(max(x1 - pad, 0)):int(x2 + pad)]
        crop = cv2.resize(crop, None, fx=320 / crop.shape[0], fy=320 / crop.shape[0])
        cv2.imwrite(str(folder / f"{n:02d}.jpg"), crop)
        listing.append({"file": f"{n:02d}.jpg", "photo": name, "gear": kind, "truth": truth, "model": answer,
                        "person_height_px": round(y2 - y1)})
    (folder / "list.json").write_text(json.dumps(listing, indent=2))
    print(len(listing), "mistakes saved")


def read_clip(path):
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            return frames, fps
        frames.append(frame)


def clips():
    """Run every clip, save the detections for the app, and score the alerts."""
    detector = Detector(json.loads(THRESHOLDS.read_text()))
    answers = json.loads(Path("samples/clips.json").read_text())
    report = {"events": 0, "caught": 0, "false_alerts": 0, "repeated_alerts": 0, "clips": {}}
    for name, answer in answers.items():
        frames, fps = read_clip(f"samples/{name}.mp4")
        monitor = CameraMonitor(name, [Zone(**z) for z in answer["zones"]], fps)
        stored = []
        for n, frame in enumerate(frames):
            problem = camera_problem(frame)
            found = [] if problem else detector.detect(frame)[0]
            monitor.step(n / fps, found, (frame.shape[1], frame.shape[0]), True, problem)
            stored.append({"camera": problem, "found": [[d.label, round(d.score, 3), [round(v, 1) for v in d.box]] for d in found]})
        Path(f"samples/{name}.json").write_text(json.dumps(stored, separators=(",", ":")))

        used, rows = set(), []
        for event in answer["true_events"]:
            hits = [a for a in monitor.log.alerts if a.kind == event["kind"] and event["zone"] in (a.zone, None)
                    and a.start <= event["end"] + 1 and (a.end is None or a.end >= event["start"])]
            used |= {id(a) for a in hits}
            rows.append({**event, "alerts": len(hits),
                         "seconds_until_alert": round(min(a.start for a in hits) - event["start"], 3) if hits else None})
        false = [f"{a.who}: {a.text} at {a.start:.1f}s" for a in monitor.log.alerts if id(a) not in used]
        report["events"] += len(rows)
        report["caught"] += sum(r["alerts"] > 0 for r in rows)
        report["repeated_alerts"] += sum(max(r["alerts"] - 1, 0) for r in rows)
        report["false_alerts"] += len(false)
        report["clips"][name] = {"events": rows, "false_alerts": false}
    save("clips", report)


def save(name, data):
    RESULTS.mkdir(exist_ok=True)
    data = {"model": MODEL.name, **data}
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    {"compare": compare, "parity": parity, "thresholds": choose_thresholds, "test": test, "clips": clips}[sys.argv[1]]()
