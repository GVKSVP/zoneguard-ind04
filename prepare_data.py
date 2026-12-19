"""Build the training folders: keep 6 classes, and keep lookalike photos in the same part.

The official validation part stays validation. The test part (100 images) is cut out of
the official training part, because the dataset has no test part of its own.
"""
import json
import random
import shutil
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

RAW = Path("data/raw/cppe/construction-ppe")
OUT = Path("data/ppe")
NAMES = ["person", "helmet", "vest", "no_helmet", "no_vest", "forklift"]
OLD_TO_NEW = {5: 0, 0: 1, 2: 2, 6: 3, 11: 4, 10: 5}  # dataset class id -> our class id
SAME_SCENE = 0.93  # image similarity (0 to 1) above which two photos count as lookalikes
TEST_IMAGES = 100
MAX_SIDE = 1280  # pixels


def image_features(files):
    """Describe each photo as a list of numbers, so that similar photos can be found."""
    weights = ResNet18_Weights.DEFAULT
    net = resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, prepare = net.eval().to(device), weights.transforms()
    rows = []
    with torch.no_grad():
        for start in range(0, len(files), 32):
            batch = [prepare(Image.open(f).convert("RGB")) for f in files[start:start + 32]]
            rows.append(net(torch.stack(batch).to(device)).cpu())
    return torch.nn.functional.normalize(torch.cat(rows), dim=1)


def group_lookalikes(features):
    """Give the same group number to photos that are connected by high similarity."""
    parent = list(range(len(features)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    similar = features @ features.T
    for a, b in (similar > SAME_SCENE).nonzero().tolist():
        if a < b:
            parent[root(b)] = root(a)
    return [root(i) for i in range(len(features))]


def main():
    files = sorted((RAW / "images").glob("*/*.jpg"))
    groups = group_lookalikes(image_features(files))
    official = [f.parent.name for f in files]

    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)

    # A group that touches the official validation part goes there completely.
    part, free = {}, []
    for g, items in members.items():
        if any(official[i] == "val" for i in items):
            part[g] = "val"
        else:
            free.append(g)
    random.Random(0).shuffle(free)
    count = 0
    for g in free:
        part[g] = "test" if count < TEST_IMAGES else "train"
        count += len(members[g])

    shutil.rmtree(OUT, ignore_errors=True)
    report = {"images": {}, "boxes": {}, "lookalike_groups": sum(len(m) > 1 for m in members.values()),
              "moved_from_train_to_val": 0}
    for i, f in enumerate(files):
        p = part[groups[i]]
        report["moved_from_train_to_val"] += p == "val" and official[i] == "train"
        for kind in ("images", "labels"):
            (OUT / kind / p).mkdir(parents=True, exist_ok=True)
        photo = Image.open(f).convert("RGB")
        photo.thumbnail((MAX_SIDE, MAX_SIDE))  # the originals are so large that training runs out of memory
        photo.save(OUT / "images" / p / f.name, quality=92)
        lines = []
        for line in (RAW / "labels" / official[i] / f"{f.stem}.txt").read_text().splitlines():
            old, *box = line.split()
            if int(old) in OLD_TO_NEW:
                new = OLD_TO_NEW[int(old)]
                lines.append(" ".join([str(new), *box]))
                counts = report["boxes"].setdefault(p, dict.fromkeys(NAMES, 0))
                counts[NAMES[new]] += 1
        (OUT / "labels" / p / f"{f.stem}.txt").write_text("\n".join(lines))
        report["images"][p] = report["images"].get(p, 0) + 1

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    Path("results").mkdir(exist_ok=True)
    Path("results/dataset.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
