import argparse
import os
import re

import numpy as np

SCENES = {1: "cubby", 2: "dresser", 3: "merged_cubby"}

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--motion-len", type=int, default=16)
ap.add_argument("--max-poses", type=int, default=0)
ap.add_argument("--out", default="test_data_mpinet")
ap.add_argument("--random-len", type=int, nargs=2, metavar=("MIN", "MAX"))  # random motion lengths in [MIN, MAX] instead of --motion-len
ap.add_argument("--seed", type=int, default=0)  # seed for --random-len
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)

# Regexes for parsing files
# One number, like 0.8626, -0.379, or 1e-05
NUM = r"[-+0-9.eE]+"
# One vector: {x, y, z}
VEC = rf"\{{\s*({NUM}),\s*({NUM}),\s*({NUM})\s*\}}"
# One child box: {{center}, {half size}}, or {} for an empty slot
BOX = re.compile(rf"\{{\s*{VEC},\s*{VEC}\s*\}}|\{{\}}")
# One whole number, like 9 or -1
INT = r"-?\d+"
# The 8 statuses: {2, 2, 0, 2, 0, 2, 0, 0}
STATUSES = r"\{(?P<statuses>[-\d,\s]+)\}"
# Start of an entry: {child_address, {8 statuses}, ...
ENTRY_START = re.compile(rf"\{{\s*(?P<address>{INT}),\s*{STATUSES}")


def split_entries(text):
    body = text[text.index("= {") + 3:]
    entries = []
    depth = 0
    for i, ch in enumerate(body):
        if ch == "{":
            depth += 1
            if depth == 2:
                start = i
        elif ch == "}":
            if depth == 2:
                entries.append(body[start:i + 1])
            depth -= 1
            if depth == 0:
                break
    return entries


def octree_obstacles(path):
    text = open(path).read()
    obstacles = []

    for entry in split_entries(text):
        start = ENTRY_START.match(entry)

        statuses = []
        for x in start.group("statuses").split(","):
            statuses.append(int(x))

        children = []
        for child in BOX.finditer(entry[start.end():]):
            children.append(child)
            if len(children) == 8:
                break

        for i in range(8):
            if statuses[i] == 2:
                box = []
                for g in range(1, 7):
                    box.append(float(children[i].group(g)))
                obstacles.append(box)

    return np.asarray(obstacles, dtype=np.float64)


for sid, name in SCENES.items():
    rows = np.loadtxt(os.path.join(args.src, "obb_files", f"{name}_obbs.csv"), delimiter=",", skiprows=1)
    P = int(rows[:, 0].max()) + 1
    L = int(rows[:, 1].max()) + 1
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    if args.max_poses:
        P = min(P, args.max_poses)
        rows = rows[: P * L]

    centers = rows[:, 2:5]
    axes = rows[:, 5:14].reshape(-1, 3, 3)
    halves = rows[:, 14:17] / 2
    obstacles = octree_obstacles(os.path.join(args.src, "include", "octrees", f"mpinet_{name}_octree.h"))

    # obb_t: center[3], half_extent[3], axis[3][3]
    obbs = np.concatenate([centers, halves, axes.reshape(-1, 9)], axis=1).astype(np.float32)
    # aabb_t: center[3], half_extent[3]
    aabbs = obstacles.astype(np.float32)

    # Motions: consecutive chunks of the trajectory
    if args.random_len:
        # Same path, cut into chunks of random length between MIN and MAX
        lengths, used = [], 0
        while used < P:
            n = min(int(rng.integers(args.random_len[0], args.random_len[1] + 1)), P - used)
            lengths.append(n)
            used += n
        lengths = np.array(lengths)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        motions = np.stack([starts, lengths], axis=1).astype(np.uint32)
    else:
        starts = np.arange(0, P, args.motion_len)
        motions = np.stack([starts, np.minimum(args.motion_len, P - starts)], axis=1).astype(np.uint32)

    # Labels: 2 = no reference answer, so main.cpp skips the check
    labels = np.full(P * L, 2, dtype=np.uint8)

    header = np.array([sid, len(motions), P, L, len(aabbs), 60, 24], dtype=np.uint32)
    path = os.path.join(args.out, f"data_{sid}.bin")
    with open(path, "wb") as f:
        for part in (header, obbs, aabbs, motions, labels):
            f.write(part.tobytes())

    print(f"data_{sid}.bin ({name}): poses={P} links/pose={L} obstacles={len(aabbs)} motions={len(motions)}")