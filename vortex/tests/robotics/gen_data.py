import numpy as np
import pickle
from pathlib import Path
from robots import Robot, ROBOTS
import os
import argparse

OBB_DT = np.dtype([("center", "<f4", 3), ("half_extent", "<f4", 3), ("axis", "<f4", (3, 3))])
AABB_DT = np.dtype([("center", "<f4", 3), ("half_extent", "<f4", 3)])
MOTION_DT = np.dtype([("first_pose", "<u4"), ("num_poses", "<u4")])
HEADER_DT = np.dtype([("seed", "<u4"), ("num_motions", "<u4"), ("num_poses", "<u4"), ("links_per_pose", "<u4"), ("num_obstacles", "<u4"), ("obb_size", "<u4"), ("aabb_size", "<u4")])

ap = argparse.ArgumentParser()
ap.add_argument("--voxel", type=float, default=0.0) # voxel side in metres, setting it to 0 makes it use the og obstacle boxes
args = ap.parse_args()

# Voxelizes the inputted obstacles based on their locations and the voxel size.
def voxelize(obstacle_centers, obstacle_half_extents, voxel_size):
    centers = np.asarray(obstacle_centers, dtype=np.float64)
    half_extents = np.asarray(obstacle_half_extents, dtype=np.float64)
    
    # Obtain obstale corners
    low, high = centers - half_extents, centers + half_extents
    
    # collect voxel cells for each obstacle
    cells = []
    piece_lo = []
    piece_hi = []
    for i in range(len(centers)):
        # Obstacles overlap voxels within the below ranges across the three axes
        idx_low = np.floor(low[i] / voxel_size).astype(np.int64)
        idx_high = np.ceil(high[i] / voxel_size).astype(np.int64)
        
        # converts the voxel ranges into a meshgrid, then flattens them into a contiguous array of all voxels hit by the obstacle
        gx, gy, gz = np.meshgrid(np.arange(idx_low[0], idx_high[0]),
                                 np.arange(idx_low[1], idx_high[1]),
                                 np.arange(idx_low[2], idx_high[2]), indexing="ij")

        cell = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        
        lo = np.maximum(cell * voxel_size, low[i])
        hi = np.minimum((cell + 1) * voxel_size, high[i])
        
        piece_lo.append(lo)
        piece_hi.append(hi)
        cells.append(cell)

    all_cells = np.concatenate(cells)
    all_lo = np.concatenate(piece_lo)
    all_hi = np.concatenate(piece_hi)
    
    # remove duplicate cells
    idx, inverse = np.unique(all_cells, axis = 0, return_inverse=True)
    
    # merging cells that touch the same indices
    merged_lo = np.full((len(idx), 3),  np.inf)
    merged_hi = np.full((len(idx), 3), -np.inf)
    
    np.minimum.at(merged_lo, inverse, all_lo)
    np.maximum.at(merged_hi, inverse, all_hi)
    
    # sorting the indices using a Morton code, goal is to get the voxels into octants so we can divide them in the BVH tree in the order an octotree would traverse them.
    unsigned_idx = (idx - idx.min(axis=0)).astype(np.uint64)
    code = np.zeros(len(unsigned_idx), dtype=np.uint64)
    nbits = int(unsigned_idx.max()).bit_length()
    
    for bit in range(nbits):
        for axis in range(3):
            code |= ((unsigned_idx[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
            
    order = np.argsort(code, kind="stable")
    merged_lo = merged_lo[order]
    merged_hi = merged_hi[order]
    
    voxel_centers = (merged_lo + merged_hi) / 2
    voxel_half_extents = (merged_hi - merged_lo) / 2
    return voxel_centers, voxel_half_extents
    

def load_data_from_pid(trace_directory, pid, bot):
    trace_dir = Path(trace_directory)
    
    return load_data(trace_dir / f"link_info_{pid}.pkl", trace_dir / f"obstacles_{pid}.pkl", bot)

# loads the data from the pybullet runs. Technically the kernel spec doesn't require the motion labels, but we might be able to utilize them for comparison later.
def load_data(link_info_path, obstacles_path, bot: Robot):
    with open(link_info_path, "rb") as f:
        poses, labels = pickle.load(f)
    with open(obstacles_path, "rb") as f:
        obstacles = pickle.load(f)
    motion_poses = []
    motion_lengths = []
    motion_labels = []
    
    for pose_set, label_set in zip(poses, labels):
        n = len(pose_set)
        if n == 0:
            continue
        elif n == 1:
            order = [0]
        elif n == 2:
            order = [0,1]
        else:
            order = [0] + list(range(3,n)) + [1]
        
        poses_np = np.asarray(pose_set, dtype=np.float64)
        motion_poses.append(poses_np[order])
        motion_lengths.append(len(order))
        # The trace uses 1 = free, 0 = collision.
        # The kernel uses 1 = collided, so flip the labels here.
        motion_labels.append(1-np.asarray(label_set, dtype=np.uint8)[order])
    
    if len(motion_poses) == 0:
        return None
    
    concat_poses = np.concatenate(motion_poses)
    centers, axes, half_extents = bot.link_obbs(concat_poses)
    
    obstacle_centers = []
    obstacle_half_extents = []
    for obstacle_half_extent, obstacle_center in obstacles:
        obstacle_centers += [obstacle_center]
        obstacle_half_extents += [obstacle_half_extent]
        
    labels_out = np.concatenate(motion_labels)
    return motion_lengths, centers, axes, half_extents, obstacle_centers, obstacle_half_extents, labels_out

def write_data_to_bin(motion_lengths, centers, axes, half_extents, obstacle_centers, obstacle_half_extents, labels, output_directory, output_file, pid):
    output_dir = Path(output_directory)
    num_poses, num_links = centers.shape[:2] # For the iiwa, num links should always be 7
    
    obb_data = np.zeros(num_poses * num_links, dtype=OBB_DT)
    obb_data["center"] = centers.reshape(-1, 3)       # stored in pose major order, so all poses for a motion are contiguous, index is pose * num_links_per_pose + link
    obb_data["half_extent"] = half_extents.reshape(-1, 3)
    obb_data["axis"] = axes.reshape(-1, 3, 3)       # row i = obb axis i

    # print(obb_data["center"].shape)
    # print(obb_data["half_extent"].shape)
    # print(obb_data["axis"].shape)

    aabb_data = np.zeros(len(obstacle_centers), dtype=AABB_DT)
    aabb_data["center"] = obstacle_centers
    aabb_data["half_extent"] = obstacle_half_extents

    lengths = np.asarray(motion_lengths)
    motions = np.zeros(len(lengths), dtype=MOTION_DT)
    motions["first_pose"] = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    motions["num_poses"] = lengths

    header = np.zeros(1, dtype=HEADER_DT)
    header["seed"] = pid                # don't really have a seed rn so just storing the pid for reference.
    header["num_motions"] = len(motion_lengths)
    header["num_poses"] = num_poses
    header["links_per_pose"] = num_links
    header["num_obstacles"] = len(obstacle_centers)
    header["obb_size"], header["aabb_size"] = OBB_DT.itemsize, AABB_DT.itemsize

    # The data write order is important, it needs to be read back by main.cpp in the same order.
    output_path = output_dir / output_file
    with open(output_path, "wb") as f:
        for arr in (header, obb_data, aabb_data, motions, labels):
            arr.tofile(f)
    
    
    
    # Validation check for the data to make sure it's outputting properly, shouldn't be ran during actual use.
    # h = np.fromfile(output_path, HEADER_DT, count=1)
    # off = HEADER_DT.itemsize
    
    # obb2 = np.fromfile(output_path, OBB_DT, count=num_poses*num_links, offset=off);
    # off += obb2.nbytes
    
    # aabb2 = np.fromfile(output_path, AABB_DT, count=len(obstacle_centers), offset=off);
    # off += aabb2.nbytes
    
    # mot2 = np.fromfile(output_path, MOTION_DT, count=len(motion_lengths), offset=off)
    
    # for a, b in zip(obb_data, obb2):
    #     assert(a == b)
        
    # for a, b in zip(aabb2, aabb_data):
    #     assert(a == b)
        
    # print(mot2)
    
    # print(h)
    # assert(os.path.getsize(output_path) == 32 + 60*num_poses*num_links + 24*len(obstacle_centers) + 8*len(motion_lengths))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    trace_dir = here + "/../../../coll_prediction_artifact/trace_generation/bit_planning/logfiles_BIT_link"
    output_dir = here + "/test_data" if args.voxel == 0 else here + "/test_data_vox" + str(round(args.voxel * 100))   #tags the new dir with the voxel size in cm, not meters so we can remove decimals.
    os.makedirs(output_dir, exist_ok=True)
    
    for pid in range(2000, 2200):
        motion_lengths, centers, axes, half_extents, obstacle_centers, obstacle_half_extents, labels = load_data_from_pid(trace_dir, pid, ROBOTS["iiwa"])
        
        if args.voxel > 0:
            obstacle_centers, obstacle_half_extents = voxelize(obstacle_centers, obstacle_half_extents, args.voxel)
        
        # print(centers.shape)
        # print(half_extents.shape)
        # print(axes.shape)
        # print(motion_lengths)
        write_data_to_bin(motion_lengths, centers, axes, half_extents, obstacle_centers, obstacle_half_extents, labels, output_dir, f"data_{pid}.bin", pid)
    pass