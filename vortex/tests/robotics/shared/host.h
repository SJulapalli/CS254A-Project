#ifndef _HOST_H_
#define _HOST_H_

// Host-only code shared by every test's main.cpp. Kernels must not include this.

#include <vortex2.h>
#include "types.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <unistd.h>
#include <vector>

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

// CSP order (Shah et al., ISCA 2023) with step size 8:
// 0, 8, 16, ..., then 1, 9, 17, ..., up to 7, 15, 23, ...
static inline void csp_rearrange(std::vector<obb_t>& obbs, std::vector<uint8_t>& labels,
                                 const std::vector<motion_t>& motions, uint32_t L) {
    std::vector<obb_t> new_obbs = obbs;
    std::vector<uint8_t> new_labels = labels;

    for (const motion_t& m : motions) {
        uint32_t destination = m.first_pose;
        // mod 8
        for (uint32_t o = 0; o < 8; o++) {
            // +=8 until we reach the end
            for (uint32_t p = o; p < m.num_poses; p += 8) {
                uint32_t src = m.first_pose + p;
                for (uint32_t k = 0; k < L; k++) {
                    new_obbs[destination * L + k]   = obbs[src * L + k];
                    new_labels[destination * L + k] = labels[src * L + k];
                }
                destination++;
            }
        }
    }


    obbs   = new_obbs;
    labels = new_labels;
}

void check_labels(const std::vector<result_t>& actual, uint32_t num_motions,
                  int& errors, uint32_t& misses, uint32_t& extras) {
    // Check GPU results against PyBullet labels
    // Only reports error if PyBullet says collided but GPU says free.
    uint32_t L = header.links_per_pose;
    for (uint32_t i = 0; i < num_motions; ++i) {
        const motion_t& motion = motions[i];
        // Label 2 = no reference answer (e.g. RoboGPU scenes): skip the PyBullet check
        if (labels[motion.first_pose * L] == 2) continue;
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
}

void print_result(uint64_t total_cdq, uint64_t total_box_tests, uint32_t misses, uint32_t extras,
                  uint64_t cores, uint64_t warps, uint64_t threads) {
    std::printf("RESULT: motions=%u poses=%u obstacles=%u cdq=%lu box_tests=%lu misses=%u extras=%u cores=%lu warps=%lu threads=%lu\n",
                header.num_motions, header.num_poses, header.num_obstacles, (unsigned long)total_cdq, (unsigned long)total_box_tests, misses, extras, (unsigned long)cores, (unsigned long)warps, (unsigned long)threads);
}

int finish(int errors, uint32_t extras, uint32_t num_motions) {
    if (extras) {
        std::printf("%u of %u motions: PyBullet said free but box said collided\n",
                    extras, num_motions);
    }

    if (errors) {
        std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
        return errors;
    }

    std::cout << "PASSED!" << std::endl;

    return 0;
}
} // namespace

#endif
