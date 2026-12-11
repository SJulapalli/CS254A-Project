# Robot Collision Detection on Vortex

CS254A (Fall 2026) project. We reproduce the collision prediction idea and CSP ordering from
Collision Prediction for Robotics Accelerators, ISCA 2024 and RTU collision checks from Liu et al., RoboGPU: Accelerating GPU Collision Detection. Tests are done on KUKA iiwa arm planned with BIT* planner (following 2024 paper) and on the Mpinet scenes (following 2026 paper). Also added a new split kernel (one warp per motion with a vote to stop when any thread detects a collision) and combine the good results from both papers (CSP and RTU).

This repo utilizes Vortex 3.0 (commit 942e381aa) with the v3.0.2 toolchain. If a fresh installation of Vortex is required, please utilize the same version as different Vortex versions gave us different cycle counts.

!!!IT IS RECOMMENDED TO DELETE OR MOVE EXISTING TEST DATA PRIOR TO RESULTS VALIDATION TO AVOID CONFUSION!!!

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

To generate KUKA data with more obstacles, gen_data.py can cut every obstacle box into smaller voxels. This is the preferred approach for the RTU acceleration tests, as the RoboGPU paper tested their paper on similarly voxelized data. Voxelized test data can be generated from the Kuka dataset with the following command:

```
python3 vortex/tests/robotics/gen_data.py --voxel 0.08
```

--voxel is the cube size in meters. Thus (--voxel 0.08) generates 8cm boxes, and will go in test_data_vox8 folder.

MpiNet data is already voxelized, and does not benefit from this step. Matching MpiNet voxelization requires voxels within 1-5 cm.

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

## OBB walker in RTL (RTU area)

rt_mod runs each link's collision check inside the RTU: the RTU walks the
obstacle tree and tests the link's oriented box (OBB) against each obstacle box.
In SimX this is the OBBWalker (vortex/sim/simx/rtu/rtu_walker.cpp). To see how
much hardware that takes, we wrote it in RTL, checked it against SimX, and
synthesized it for its area.

One request is one OBB query. The unit walks the 4-wide tree depth first (32-entry
stack), tests each child box against the OBB with the 15-axis separating axis
test (SAT), tests the obstacle boxes in each leaf it reaches, and stops at the
first hit. It returns hit/miss, the obstacle hit, and the same counters SimX
reports (nodes, leaves, SAT tests, edge-axis tests, stack restarts).

The RTL is in vortex/hw/rtl/rtu/:

```
VX_rtu_obb_walker.sv   top: tree walk, stack, memory reads, counters
VX_rtu_obb_setup.sv    once per query: the OBB's part of each of the 15 SAT axes
VX_rtu_obb_box.sv      decodes the child boxes stored in a tree node
VX_rtu_obb_sat_pe.sv   15-axis SAT, one box per cycle (54 FP multipliers, 48 FP adders)
VX_rtu_obb_dot3.sv     3-element dot product
VX_rtu_obb_fadd.sv     FP32 add/subtract on Vortex's VX_fma_unit
VX_rtu_obb_fmul.sv     FP32 multiply on Vortex's VX_fma_unit
```

The test and the area script are in vortex/hw/unittest/rtu_obb_walker/.

### 1. Check that it works

The test needs Linux, so run it in WSL, in the same setup used for run_all.py.
It uses Verilator from the Vortex toolchain (run `./ci/toolchain_install.sh --verilator`
from vortex/ if it is missing). It reads the .bin files made in the sections above.

From vortex/build:

```
../configure
cd hw/unittest/rtu_obb_walker
make
./rtu_obb_walker ../../../../tests/robotics/test_data_vox8/data_2000.bin
```

`../configure` copies the test's Makefile into the build folder (needed once).
`make` builds the RTL with Verilator and SimX's walker as the reference, which
takes a few minutes. If it runs out of memory, use `make THREADS=2`.

The test builds the same obstacle tree rt_mod builds and runs every OBB query
through both the RTL and SimX's OBBWalker. Hit/miss, the obstacle hit, and all
five counters must match. Each result is also checked against a brute-force test
of the OBB against every obstacle.

```
data=../../../../tests/robotics/test_data_vox8/data_2000.bin motions=56 poses=72 links=7 obstacles=464 scene=20432B leaves=240 latency=20
[cdq] queries=376 hits=7
[cdq] bvh_nodes=850 bvh_leaves=7 sat_tests=3412 sat_edge=518 stack_restarts=0
[cdq] line_fetches=1858 cycles=111690 avg_cycles=297.0 max_cycles=965
[cdq] mismatches: vs SimX=0 vs brute force=0 stack overflows=0
PASSED
```

- queries: the OBB queries rt_mod's kernel makes (per motion: poses in order,
  links in order, stop at the first collision)
- bvh_*: totals; they equal the rtu-stats of a SimX run of rt_mod on the same problem
- cycles: RTL cycles, with 20 cycles of memory latency per 64-byte line
- mismatches: must all be 0

Options:

```
--all         check every link box in the file, not only rt_mod's queries
--random N    also check N random OBBs (half placed against an obstacle, to test near misses)
--latency L   memory latency in cycles (default 20)
--seed S      seed for --random
```

We checked KUKA vox8 problems 2000 and 2001 (also with --all and --random) and
MπNet scenes 1 to 3, with 0 mismatches.

### 2. Check its area

synth.py converts the RTL to Verilog with sv2v, then synthesizes it with Yosys
onto the Nangate 45nm cell library (vortex/hw/syn/libs/, the FreePDK45 library
RoboGPU reports area with). It does not need a Vortex build, and it runs in WSL
or in Windows PowerShell.

Install the tools (these versions give the numbers below).

WSL:

```
sudo apt install python3-venv unzip wget
python3 -m venv ~/synth-env
source ~/synth-env/bin/activate
pip install yowasp-yosys==0.71.0.0.post1285
wget https://github.com/zachjs/sv2v/releases/download/v0.0.13/sv2v-Linux.zip
unzip sv2v-Linux.zip -d ~/sv2v
```

Run `source ~/synth-env/bin/activate` again in each new terminal.

PowerShell (Python 3 from python.org):

```
python -m pip install yowasp-yosys==0.71.0.0.post1285
Invoke-WebRequest https://github.com/zachjs/sv2v/releases/download/v0.0.13/sv2v-Windows.zip -OutFile sv2v.zip
Expand-Archive sv2v.zip $HOME\sv2v
```

Run it from the top of the repo.

WSL:

```
python3 vortex/hw/unittest/rtu_obb_walker/synth.py --sv2v ~/sv2v/sv2v-Linux/sv2v --out ~/synth_walker
```

PowerShell:

```
python vortex\hw\unittest\rtu_obb_walker\synth.py --sv2v $HOME\sv2v\sv2v-Windows\sv2v.exe --out $HOME\synth_walker
```

The full walker takes about 15 to 30 minutes. To try it quickly, synthesize one
block by naming it first, for example `synth.py VX_rtu_obb_box ...` (about a
minute, 75,824 µm²).

It prints the total and each block's area in µm²:

```
VX_rtu_obb_walker: 1,024,957 um^2 (1.025 mm^2), yosys 15.0 min
  own logic                         41,803
  1 x VX_rtu_obb_box                76,567
  1 x VX_rtu_obb_sat_pe            815,429
  1 x VX_rtu_obb_setup              91,158
```

| Block | Area (µm²) | Share |
|---|---:|---:|
| SAT test (VX_rtu_obb_sat_pe) | 815,429 | 79.6% |
| Per-query setup (VX_rtu_obb_setup) | 91,158 | 8.9% |
| Box decode (VX_rtu_obb_box) | 76,567 | 7.5% |
| Tree walk, stack, line buffer (own logic) | 41,803 | 4.1% |
| Total | 1,024,957 (≈1.02 mm²) | |

The full report is reports/stat.txt in the --out folder. The area is the total
cell area at the library's typical corner, without wiring. 93% of it is the 124
FP units (60 multipliers at 9,403 µm² each, 64 adders at 6,145 µm² each, all
Vortex's VX_fma_unit).

### 3. Compared with the RTU

The RTU already in Vortex (vortex/hw/rtl/rtu/VX_rtu_core.sv), synthesized the
same way, is about 1.40 mm². This number is not scripted in the repo: we
synthesized the RTU with its FP units and SRAMs left out, then added the area of
each FP unit type times its count and an SRAM estimate from
vortex/hw/syn/yosys/sram_cost.py.

The walker is new hardware, separate from the RTU. Adding it makes the RTU about
73% bigger (about 2.4 mm² in total). If it shared the RTU's stack, memory
reads, and node decoding, about 0.85 to 0.9 mm² of it would be new (about 65%).
