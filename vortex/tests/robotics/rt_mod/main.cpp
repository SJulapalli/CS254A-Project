#include <vortex2.h>
#include "common.h"  // already includes types.h so don't double include
#include "../shared/box_test.h"
#include <rtu_cfg.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <unistd.h>
#include <vector>
#include <algorithm>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {
const char* kernel_file = "kernel.vxbin";
const char* data_file   = "data.bin";

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "f:k:h")) != -1) {
        switch (c) {
            case 'f': data_file   = optarg; break;
            case 'k': kernel_file = optarg; break;
            default:
                std::cout << "Usage: [-k kernel] [-f file] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
}

file_header_t header;
std::vector<obb_t> obbs;
std::vector<rt_obb_t> obbs_padded;
std::vector<aabb_t> obstacles;
std::vector<motion_t> motions;
std::vector<uint8_t> labels;
std::vector<uint8_t> scene;
std::vector<rt_proc_box_t> boxes; // No longer "grown" as there's no radius increase.
// float radius = 0;
uint32_t leaf_count = 0;
static const rt_proc_box_t EMPTY_BOX = {{ INFINITY,  INFINITY,  INFINITY},
                                        {-INFINITY, -INFINITY, -INFINITY}};


// Merges box a and b into a single bounding box.
static rt_proc_box_t merge(const rt_proc_box_t& a, const rt_proc_box_t& b) {
    rt_proc_box_t out;

    for (uint32_t dim = 0; dim < 3; dim++) {
        out.min[dim] = std::min(a.min[dim], b.min[dim]);
        out.max[dim] = std::max(a.max[dim], b.max[dim]);
    }

    return out;
}

// Quantizes the child node.
static void quantize(rt_bvh4_node_t* node, const rt_proc_box_t& bounds, const rt_proc_box_t* child_bounds, uint32_t n) {
    float origin_f;
    double origin, extent, step, quant_low, quant_high;
    int exp;

    for (uint32_t dim = 0; dim < 3; dim++) {
        origin_f = bounds.min[dim] - RT_QUANT_PAD;
        origin = origin_f;
        extent = ((double) bounds.max[dim] + RT_QUANT_PAD) - origin;
        exp = (int) std::ceil(std::log2(extent / 253.0));
        step = std::ldexp(1.0, exp);

        node->origin[dim] = origin_f;
        node->exp[dim] = (int8_t) exp;

        for (uint32_t child = 0; child < n; child++) {
            quant_low = std::floor(((double) child_bounds[child].min[dim] - RT_QUANT_PAD - origin) / step);
            quant_high = std::ceil (((double) child_bounds[child].max[dim] + RT_QUANT_PAD - origin) / step);
            
            node->qmin[child][dim] = (uint8_t) std::min(std::max(quant_low, 0.0), 255.0);
            node->qmax[child][dim] = (uint8_t) std::min(std::max(quant_high, 0.0), 255.0);
        }
    }
}

// Builds a node from the given information
// Covers obstacles [first, first + count), and returns the child word the parent stores. Sets bounds to the union of the range's grown boxes.
static uint32_t build_node(uint32_t first, uint32_t count, rt_proc_box_t& bounds) {
    uint32_t offset = scene.size();
    bounds = EMPTY_BOX;

    if (count <= LEAF_SIZE) {
        scene.resize(offset + sizeof(rt_leaf_header_t) + sizeof(rt_proc_box_t) * count);
        
        rt_leaf_header_t*  leaf_header;
        // rt_proc_box_t*  proc_box;
        aabb_t* obstacle_data = reinterpret_cast<aabb_t*>(scene.data() + offset + sizeof(rt_leaf_header_t));
        leaf_header = reinterpret_cast<rt_leaf_header_t*>(scene.data() + offset);
        // proc_box = reinterpret_cast<rt_proc_box_t*>(scene.data() + offset + sizeof(rt_leaf_header_t));

        leaf_header->kind_count = RTU_BVH_KIND_LEAF_PROC | (count << RTU_BVH_COUNT_SHIFT);
        leaf_header->prim_base = first;
        
        for (uint32_t i = 0; i < count; i++) {
            obstacle_data[i] = obstacles[first + i]; // Also storing exact obstacle data 
            // proc_box[i] = boxes[first + i];
            bounds = merge(bounds, boxes[first + i]);
        }
        
        leaf_count++;
        return offset | RTU_BVH_CHILD_LEAF_FLAG; // Leaf flag gets stored in bit 31.
    }

    scene.resize(offset + sizeof(rt_bvh4_node_t));
    
    uint32_t chunk = ((count + 3) / 4); // replicates ceil functionality without making count a float.
    uint32_t n = 0;
    uint32_t words[4] = {0, 0, 0, 0};
    rt_proc_box_t child_bounds[4];

    // Build children and get current node's bounds. Also updates bounds
    for (uint32_t start = 0; start < count; start += chunk) {
        words[n] = build_node(first + start, std::min(chunk, count - start), child_bounds[n]);
        bounds = merge(bounds, child_bounds[n]);
        n++;
    }

    rt_bvh4_node_t* node = reinterpret_cast<rt_bvh4_node_t*>(scene.data() + offset);
    node->kind = RTU_BVH_KIND_INTERNAL | (n << RTU_BVH_COUNT_SHIFT);
    
    for (uint32_t child = 0; child < n; child++) {
        node->child_offsets[child] = words[child];
    }

    // quantizes all the children and updates their data in node.
    quantize(node, bounds, child_bounds, n);
    
    return offset; // no leaf tag needed as it's internal node.
}

// Read file into memory & quit if file runs out early.
void read_exact(void* dst, size_t size, size_t count, FILE* f) {
    if (std::fread(dst, size, count, f) != count) {
        std::fprintf(stderr, "file too short\n");
        std::exit(1);
    }
}

void load_file(const char* path) {
    FILE* f = std::fopen(path, "rb");
    // Check if file exists
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(1);
    }

    read_exact(&header, sizeof(header), 1, f);
    // Sanity check: struct sizes in the file must match common.h
    if (header.obb_size != sizeof(obb_t) || header.aabb_size != sizeof(aabb_t)) {
        std::fprintf(stderr, "struct size mismatch\n");
        std::exit(1);
    }

    // Read rest of data then save
    obbs.resize(header.num_poses * header.links_per_pose);
    obbs_padded.resize(obbs.size());
    obstacles.resize(header.num_obstacles);
    motions.resize(header.num_motions);

    read_exact(obbs.data(),      sizeof(obb_t),    obbs.size(),      f);
    read_exact(obstacles.data(), sizeof(aabb_t),   obstacles.size(), f);
    read_exact(motions.data(),   sizeof(motion_t), motions.size(),   f);
    labels.resize(obbs.size());
    read_exact(labels.data(), 1, labels.size(), f);
    std::fclose(f);

    for (uint32_t i = 0; i < obbs.size(); i++) {
        obbs_padded[i].obb = obbs[i];
        obbs_padded[i].pad = 0;
    }
}

void build_scene() {
    uint32_t num_obstacles = header.num_obstacles;
    uint32_t root;
    rt_scene_header_t* scene_header;
    rt_proc_box_t root_bounds;

    scene.resize(sizeof(rt_scene_header_t));
    boxes.resize(num_obstacles);
    
    for (uint32_t i = 0; i < num_obstacles; i++) {
        for (uint32_t dim = 0; dim < 3; dim++) {
            boxes[i].min[dim] = obstacles[i].center[dim] - obstacles[i].half_extent[dim]; // No longer need radius as we'll actually be running the SAT test on the RTU instead of triangle tests.
            boxes[i].max[dim] = obstacles[i].center[dim] + obstacles[i].half_extent[dim];
        }
    }

    leaf_count = 0;
    root = build_node(0, num_obstacles, root_bounds);

    scene_header = reinterpret_cast<rt_scene_header_t*>(scene.data());
    scene_header->root_offset = root & RTU_BVH_CHILD_OFFSET_MASK;
    scene_header->kind = RTU_SCENE_KIND_BVH4;
    scene_header->bytes = scene.size();
    scene_header->leaf_count = leaf_count;
}

// CPU version of the kernel: one result per question.
// Reverted back to naive's version of the check as we're no longer comparing box_test count.
std::vector<result_t> check_cpu() {
    std::vector<result_t> out(header.num_motions);
    uint32_t L = header.links_per_pose;

    // Looping over motions/questions
    for (uint32_t m = 0; m < header.num_motions; ++m) {
        result_t r = {0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF};
        const motion_t& motion = motions[m];

        // Looping over each pose in the motion
        for (uint32_t p = 0; p < motion.num_poses && !r.collided; ++p) {
            uint32_t pose = motion.first_pose + p;
            // Looping over eeach link in the pose
            for (uint32_t k = 0; k < L && !r.collided; ++k) {
                const obb_t& link = obbs[pose * L + k];
                r.cdq_count++;
                if (check_link(link, obstacles.data(), header.num_obstacles, r.box_tests)) {
                    r.collided = 1;
                    r.hit_pose = p;
                    r.hit_link = k;
                }
            }
        }
        out[m] = r;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    // Parse args (data file)
    parse_args(argc, argv);
    std::cout << "data file: " << data_file << std::endl;

    load_file(data_file);
    std::printf("motions=%u poses=%u obstacles=%u\n",
                header.num_motions, header.num_poses, header.num_obstacles);

    // compute the link OBB's radius from the first pose (it's the same across all)
    // float hx, hy, hz;
    // for (uint32_t i = 0; i < header.links_per_pose; i++) {
    //     hx = obbs[i].half_extent[0];
    //     hy = obbs[i].half_extent[1];
    //     hz = obbs[i].half_extent[2];

    //     radius = std::max(radius, std::sqrt(hx*hx + hy*hy + hz*hz));
    // }
    // radius += 1e-4f;  //protects against rounding errors.
    // std::printf("radius=%.4f\n", radius);

    build_scene();

    // Run CPU version
    std::vector<result_t> expected = check_cpu();

    /*
    for (uint32_t m = 0; m < header.num_motions; ++m) {
        const result_t& r = expected[m];
        std::printf("motion %u: collided=%u hit_pose=%u hit_link=%u cdq=%u box_tests=%u\n",
                    m, r.collided, r.hit_pose, r.hit_link, r.cdq_count, r.box_tests);
    }

    // PyBullet's answer per motion: first pose/link its label says collides
    uint32_t L = header.links_per_pose;
    for (uint32_t m = 0; m < header.num_motions; ++m) {
        const motion_t& motion = motions[m];
        uint32_t hit_pose = 0xFFFFFFFF, hit_link = 0xFFFFFFFF;
        for (uint32_t p = 0; p < motion.num_poses && hit_pose == 0xFFFFFFFF; ++p) {
            for (uint32_t k = 0; k < L; ++k) {
                if (labels[(motion.first_pose + p) * L + k]) {
                    hit_pose = p;
                    hit_link = k;
                    break;
                }
            }
        }
        std::printf("pybullet %u: collided=%u hit_pose=%u hit_link=%u\n",
                    m, hit_pose != 0xFFFFFFFF, hit_pose, hit_link);
    }
    */

    // Connect to GPU
    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    // Calculate the number of threads needed.
    // One thread per motion in the data.
    const uint32_t num_motions = header.num_motions;
    const uint32_t global_dim[1] = {num_motions};
    uint32_t grid[1], block[1];
    CHECK(vx_device_max_occupancy_grid(dev, 1, global_dim, grid, block));
    grid[0] = (num_motions + block[0] - 1) / block[0];

    // Reserve memory on the GPU for the data
    const uint64_t obb_bytes = obbs_padded.size() * sizeof(rt_obb_t);
    const uint64_t obstacle_bytes = obstacles.size() * sizeof(aabb_t);
    const uint64_t motion_bytes = motions.size() * sizeof(motion_t);
    const uint64_t result_bytes = num_motions * sizeof(result_t);

    vx_buffer_h obb_buf = nullptr, obstacle_buf = nullptr, motion_buf = nullptr, result_buf = nullptr;
    CHECK(vx_buffer_create(dev, obb_bytes, VX_MEM_READ, &obb_buf));
    CHECK(vx_buffer_create(dev, obstacle_bytes, VX_MEM_READ, &obstacle_buf));
    CHECK(vx_buffer_create(dev, motion_bytes, VX_MEM_READ, &motion_buf));
    CHECK(vx_buffer_create(dev, result_bytes, VX_MEM_WRITE, &result_buf));

    

    // Load the compiled kernel and get its entry point
    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    // Kernel arguments: GPU buffer addresses + sizes, updated to utilize rt_kernel_arg_t
    rt_kernel_arg_t kernel_arg{};
    kernel_arg.base.num_motions = num_motions;
    kernel_arg.base.links_per_pose = header.links_per_pose;
    kernel_arg.base.num_obstacles = header.num_obstacles;
    CHECK(vx_buffer_address(obb_buf, &kernel_arg.base.obb_addr));
    CHECK(vx_buffer_address(obstacle_buf, &kernel_arg.base.obstacle_addr));
    CHECK(vx_buffer_address(motion_buf, &kernel_arg.base.motion_addr));
    CHECK(vx_buffer_address(result_buf, &kernel_arg.base.result_addr));

    if (kernel_arg.base.obb_addr % 64 != 0) {
        std::fprintf(stderr, "obb buffer is not 64 byte aligned, won't align with cache lines\n");
        return 1;
    }
    
    vx_buffer_h scene_buffer = nullptr;
    CHECK(vx_buffer_create(dev, scene.size(), VX_MEM_READ, &scene_buffer));
    CHECK(vx_buffer_address(scene_buffer, &kernel_arg.scene_addr));
    CHECK(vx_enqueue_write(q, scene_buffer, 0, scene.data(), scene.size(), 0, nullptr, nullptr));

    // CPU side to store GPU results
    std::vector<result_t> actual(num_motions);

    // Copy the data from CPU to GPU
    CHECK(vx_enqueue_write(q, obb_buf, 0, obbs_padded.data(), obb_bytes, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, obstacle_buf, 0, obstacles.data(), obstacle_bytes, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, motion_buf, 0, motions.data(), motion_bytes, 0, nullptr, nullptr));

    // Define kernel settings
    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel = kern;
    li.args_host = &kernel_arg;
    li.args_size = sizeof(kernel_arg);
    li.ndim = 1;
    li.grid_dim[0] = grid[0];
    li.block_dim[0] = block[0];    

    uint64_t cores, warps, threads;
    CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES,   &cores));
    CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS,   &warps));
    CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &threads));

    // Run kernel, copy results back, and wait
    vx_event_h launch_ev = nullptr, read_ev = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(q, actual.data(), result_buf, 0, result_bytes, 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));

    // Check GPU results to CPU
    int errors = 0;
    for (uint32_t m = 0; m < num_motions; ++m) {
        const result_t& e = expected[m];
        const result_t& a = actual[m];
        if (a.collided != e.collided || a.hit_pose != e.hit_pose ||
            a.hit_link != e.hit_link || a.cdq_count != e.cdq_count) {
            std::printf("*** motion %u: got collided=%u hit_pose=%u hit_link=%u cdq=%u box_tests=%u\n",
                        m, a.collided, a.hit_pose, a.hit_link, a.cdq_count, a.box_tests);
            ++errors;
        }
    }

    // Totals for the results CSV
    uint64_t total_cdq = 0, total_box_tests = 0;
    for (uint32_t m = 0; m < num_motions; ++m) {
        total_cdq       += actual[m].cdq_count;
        total_box_tests += actual[m].box_tests;
    }
    // Check GPU results against PyBullet labels
    // Only reports error if PyBullet says collided but GPU says free.
    uint32_t L = header.links_per_pose;
    uint32_t extras = 0;
    uint32_t misses = 0;
    for (uint32_t i = 0; i < num_motions; ++i) {
        const motion_t& motion = motions[i];
        bool pybullet_collided = false;
        for (uint32_t p = 0; p < motion.num_poses && !pybullet_collided; ++p)
            for (uint32_t k = 0; k < L && !pybullet_collided; ++k)
                pybullet_collided = labels[(motion.first_pose + p) * L + k];
        // error
        if (pybullet_collided && !actual[i].collided) {
            std::printf("*** motion %u: pybullet collided, box free\n", i);
            misses++;
            ++errors;
        }
        // not error, warning
        else if (!pybullet_collided && actual[i].collided) {
            ++extras;
        }
    }

std::printf("RESULT: motions=%u poses=%u obstacles=%u cdq=%lu box_tests=%lu misses=%u extras=%u cores=%lu warps=%lu threads=%lu\n",
            header.num_motions, header.num_poses, header.num_obstacles, (unsigned long)total_cdq, (unsigned long)total_box_tests, misses, extras, (unsigned long)cores, (unsigned long)warps, (unsigned long)threads);

    // Free GPU resources
    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(result_buf);
    vx_buffer_release(motion_buf);
    vx_buffer_release(obstacle_buf);
    vx_buffer_release(obb_buf);
    vx_buffer_release(scene_buffer);
    vx_kernel_release(kern);
    vx_module_release(mod);
    vx_queue_release(q);
    vx_device_dump_perf(dev, stdout);
    vx_device_release(dev);
    

    if (extras) {
        std::printf("%u of %u motions: PyBullet said free but box said collided\n",
                    extras, num_motions);
    }

    if (errors) {
        std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
        return 1;
    }

    std::cout << "PASSED!" << std::endl;

    return 0;
}