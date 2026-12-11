# Robot Collision Detection on Vortex

CS254A (Fall 2026) project. We reproduce the collision prediction idea and CSP ordering from
Collision Prediction for Robotics Accelerators, ISCA 2024 and RTU collision checks from Liu et al., RoboGPU: Accelerating GPU Collision Detection. Tests are done on KUKA iiwa arm planned with BIT* planner (following 2024 paper) and on the Mpinet scenes (following 2026 paper). Also added a new split kernel (one warp per motion with a vote to stop when any thread detects a collision) and combine the good results from both papers (CSP and RTU).


## Generate KUKA collision data for Vortex


### 1. Install the planner's dependencies

From the top of the repo:

```
cd coll_prediction_artifact/trace_generation/bit_planning
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cpu
```

### 2. Run planner

```
mkdir -p logfiles_BIT_link
python3 eval_all.py 2000 BIT*
```

The planner runs problems 2000 to 2199, one after another. For each problem,
it writes two files to logfiles_BIT_link/:

link_info_<id>.pkl: every collision check the planner made, in order.
For each pose it checked:

- the arm's 7 joint angles (radians)
- the collision result for each of the KUKA's 7 links: 1 = free, 0 = collides

The file is a pair (poses, labels):

```
poses[question][pose]        = [a0, a1, a2, a3, a4, a5, a6]
labels[question][pose][link] = 1 or 0
```

A "question" is either one sampled pose, or a motion between two poses
(several poses along the way).

The robot base is fixed at (0, 0, 0) with no rotation, so the joint angles
and the robot model (kuka_iiwa/model_0.urdf) fully determine every link's
position and orientation.

obstacles_<id>.pkl: the problem's obstacles, as a list of
axis-aligned boxes:

```
[(half_size [hx, hy, hz], center [cx, cy, cz]), ...]
```

### 3. Convert the joint angles to boxes.

From the top of the repo:

```
mkdir -p vortex/tests/robotics/test_data
python3 vortex/tests/robotics/gen_data.py
```

For each problem 2000 to 2199, gen_data.py reads the two log files from step 2
and writes vortex/tests/robotics/test_data/data_<id>.bin, the input file for
the Vortex collision checker.

It keeps every question, both single sampled poses and motions. Each one becomes
a motion in the file (a single pose is a motion with 1 pose). The planner saves
a motion's poses as start, end, then the poses in between (the first of which
repeats the start). gen_data.py reorders them to start, in between, end, and
drops the repeat.

For each pose it turns the 7 joint angles into 7 oriented boxes, one per link,
using the KUKA model in vortex/tests/robotics/robots.py. The KUKA model uses per-link box shapes, equivalent URDF robots must also utilize per-link boxes for accuracy. A small degree of padding is added to each link's OBB, which makes each link slightly larger in the tests than the PyBullet collision mesh.

It also saves PyBullet's collision result for each link, flipped to
1 = collides, 0 = free (the opposite of the log files).

Each .bin file is laid out in this order (structs in
vortex/tests/robotics/naive/common.h):

```
header      28 bytes             problem id, counts, struct sizes
link boxes  60 bytes each        center, half size, 3 axes; index = pose * 7 + link
obstacles   24 bytes each        center, half size
motions     8 bytes each         first pose, number of poses
labels      1 byte each          PyBullet result per link box; 1 = collides
```

### 4. Voxelized Obstacles

To generate KUKA data with more obstacles, gen_data.py can cut every obstacle box into smaller voxels:

```
python3 vortex/tests/robotics/gen_data.py --voxel 0.08
```

--voxel is the cube size in meters. Thus (--voxel 0.08) generates 8cm boxes, and will go in test_data_vox8 folder.

## Generate MpiNet collision data for Vortex

### 1. Convert the scenes.

From the top of the repo:

```
cd vortex/tests/robotics
python3 robogpu_to_bin.py ../../../robogpu_artifact/code/workloads/collision_detection --random-len 4 28 --seed 0 --out test_data_mpinet_rand0
```

This reads from RoboGPU repo's scene files and writes to test_data_mpinet_rand0/data_1.bin, data_2.bin, data_3.bin, one for each scene, where Cubby = 1, Dresser = 2, and Merged Cubby = 3, in the same format as the KUKA data. Seed is to fix randomness of cutting motions (random length chosen uniform between 4-28 poses each).





## Run collision checker on Vortex

### 1. Kernel:

Each kernel is located in its own folder under vortex/tests/robotics:

```
naive             one thread per motion, sequential pose checking
predict           naive + collision prediction
csp               coarse-step (CSP) order
csp_predict       CSP + collision prediction
split             one warp per motion, warp vote stops at the first hit
split_csp         split + CSP
rt_unmod          RTU as is
rt_mod            modified RTU (tree walk and box test in RTU)
rt_mod_csp_split  rt_mod + CSP + split
```

### 2. Run:

From vortex/tests/robotics:

```
python3 run_all.py <kernel> [--data DIR] [--first N] [--last N] [--out FILE]

```
- `--data`: data folder (default test_data, the KUKA data)
- `--first`, `--last`: problems (KUKA 2000 to 2199) or scenes (MπNet 1 to 3)
- `--out`: where to save the results CSV


Examples:

```
python3 run_all.py naive                                              # all 200 KUKA problems
python3 run_all.py naive --first 2001 --last 2001                     # one KUKA problem
python3 run_all.py rt_mod --data test_data_mpinet_rand0 --first 1 --last 3   # MπNet
```

It prints one line per problem:

```
2189: PASSED  cycles=504833 cdq=413 misses=0 extras=12
```

- cycles: how long the kernel took on the GPU
- cdq: collision checks done, one per link checked against all obstacles
- misses: motions where PyBullet says collides but the boxes say free (must be 0)
- extras: motions where the boxes say collides but PyBullet says free

A problem passes when the GPU result matches the CPU result for every motion,
and (KUKA only) no motion has a miss.
