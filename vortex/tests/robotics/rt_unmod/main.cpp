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
std::vector<obb_t>    obbs;
std::vector<aabb_t>   obstacles;
std::vector<motion_t> motions;
std::vector<uint8_t> labels;
float radius = 0;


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
    obstacles.resize(header.num_obstacles);
    motions.resize(header.num_motions);

    read_exact(obbs.data(),      sizeof(obb_t),    obbs.size(),      f);
    read_exact(obstacles.data(), sizeof(aabb_t),   obstacles.size(), f);
    read_exact(motions.data(),   sizeof(motion_t), motions.size(),   f);
    labels.resize(obbs.size());
    read_exact(labels.data(), 1, labels.size(), f);
    std::fclose(f);
}

std::vector<uint8_t> scene;

void build_scene() {
    uint32_t num_obstacles = header.num_obstacles;
    
    // We're just using a single leaf for now cuz each scene doesn't have many obstacles, will need to update in the future.
    if (num_obstacles > 255) {
        std::fprintf(stderr, "leaf has too many obstacles, max is 255");
        std::exit(1);
    }

    scene.resize(sizeof(rt_scene_header_t) + sizeof(rt_leaf_header_t) + sizeof(rt_proc_box_t) * num_obstacles);

    rt_scene_header_t* scene_header;
    rt_leaf_header_t*  leaf_header;
    rt_proc_box_t*  proc_box;

    scene_header = reinterpret_cast<rt_scene_header_t*>(scene.data());
    leaf_header = reinterpret_cast<rt_leaf_header_t*>(scene.data() + sizeof(rt_scene_header_t));
    proc_box = reinterpret_cast<rt_proc_box_t*>(scene.data() + sizeof(rt_scene_header_t) + sizeof(rt_leaf_header_t));

    scene_header->root_offset = sizeof(rt_scene_header_t);
    scene_header->kind = RTU_SCENE_KIND_BVH4;
    scene_header->bytes = scene.size();
    scene_header->leaf_count = 1;

    // leaf_header's geometry_index, flags, prim_base should all be 0, so don't need to set vals.

    // Same uint32 holds both the kind of the leaf and the number of obstacles in the leaf.
    leaf_header->kind_count = RTU_BVH_KIND_LEAF_PROC | (num_obstacles << RTU_BVH_COUNT_SHIFT);

    for (uint32_t i = 0; i < num_obstacles; i++) {
        for (uint32_t dim = 0; dim < 3; dim++) {
            proc_box[i].min[dim] = obstacles[i].center[dim] - obstacles[i].half_extent[dim] - radius;
            proc_box[i].max[dim] = obstacles[i].center[dim] + obstacles[i].half_extent[dim] + radius;
        }
    }
}

// CPU version of the kernel: one result per question.
// Checks poses in order, stops at the first link that hits.
std::vector<result_t> check_cpu() {
    std::vector<result_t> out(header.num_motions);
    uint32_t L = header.links_per_pose;
    uint32_t num_obstacles = header.num_obstacles;
    rt_proc_box_t* proc_box = reinterpret_cast<rt_proc_box_t*>(scene.data() + sizeof(rt_scene_header_t) + sizeof(rt_leaf_header_t));
    bool hit, inside;
    const float* center;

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
                
                // Test now checks if the center is within an obstacle, at which point it does the obb vs aabb test. So this should match the RTU's behavior.
                center = link.center;
                hit = false;

                for (uint32_t i = 0; i < num_obstacles && !hit; i++) {
                    // Since the ray moves 1e-6f in the x-direction, we need to account for it in the test. Otherwise might have a minor divergence every now and then.
                    inside = proc_box[i].min[0] - center[0] <= RT_TMAX && center[0] <= proc_box[i].max[0]
                          && proc_box[i].min[1] <= center[1] && center[1] <= proc_box[i].max[1]
                          && proc_box[i].min[2] <= center[2] && center[2] <= proc_box[i].max[2];
                    
                    if (inside) {
                        r.box_tests++;
                        hit = obb_vs_aabb(link, obstacles[i]);
                        
                        // this doesn't need to happen here technically, but keeping it sequestered here means we don't have to reset it after each loop
                        if (hit) {
                            r.collided = 1;
                            r.hit_pose = p;
                            r.hit_link = k;
                        }
                    }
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
    float hx, hy, hz;
    for (uint32_t i = 0; i < header.links_per_pose; i++) {
        hx = obbs[i].half_extent[0];
        hy = obbs[i].half_extent[1];
        hz = obbs[i].half_extent[2];

        radius = std::max(radius, std::sqrt(hx*hx + hy*hy + hz*hz));
    }
    radius += 1e-4f;  //protects against rounding errors.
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
    const uint64_t obb_bytes = obbs.size() * sizeof(obb_t);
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

    vx_buffer_h scene_buffer = nullptr;
    CHECK(vx_buffer_create(dev, scene.size(), VX_MEM_READ, &scene_buffer));
    CHECK(vx_buffer_address(scene_buffer, &kernel_arg.scene_addr));
    CHECK(vx_enqueue_write(q, scene_buffer, 0, scene.data(), scene.size(), 0, nullptr, nullptr));

    // CPU side to store GPU results
    std::vector<result_t> actual(num_motions);

    // Copy the data from CPU to GPU
    CHECK(vx_enqueue_write(q, obb_buf, 0, obbs.data(), obb_bytes, 0, nullptr, nullptr));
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
            a.hit_link != e.hit_link || a.cdq_count != e.cdq_count ||
            a.box_tests != e.box_tests) {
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