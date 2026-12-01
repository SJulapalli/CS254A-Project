import trimesh  # run "pip install trimesh" before running this script
# from robots import ROBOTS, Robot
import numpy as np

link_box_min = []
link_box_max = []

for i in range(1, 8):
    mesh = trimesh.load("/Users/Suhas/CS254A-Project/trace_generation/bit_planning/kuka_iiwa/meshes/link_" + str(i) + ".stl")

    # print(mesh.vertices)

    link_box_min += [mesh.vertices.min(axis=0).tolist()]
    link_box_max += [mesh.vertices.max(axis=0).tolist()]

print(link_box_min)
print(link_box_max)