#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "../shared/types.h"
#include "../shared/box_test.h"

// One block = 4 warps, like naive. Each warp gets one motion.
// The threads of a warp split the motion's links in naive order:
// in each step, thread t checks link number start + t.
// After each step the warp votes. If any thread hit, the whole motion stops.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    auto obbs      = reinterpret_cast<const obb_t*>(arg->obb_addr);
    auto obstacles = reinterpret_cast<const aabb_t*>(arg->obstacle_addr);
    auto motions   = reinterpret_cast<const motion_t*>(arg->motion_addr);
    auto results   = reinterpret_cast<result_t*>(arg->result_addr);
    uint32_t L = arg->links_per_pose;

    uint32_t G = vx_num_threads();          // threads per warp = links per step
    uint32_t W = blockDim.x / G;            // warps per block
    uint32_t w = threadIdx.x / G;           // this thread's warp in the block
    uint32_t t = threadIdx.x % G;           // this thread's slot in each step
    uint32_t m = blockIdx.x * W + w;        // motion of this warp

    // Warps past the last motion get no links (but still reach the barrier below)
    motion_t motion = {0, 0};
    if (m < arg->num_motions)
        motion = motions[m];
    uint32_t total = motion.num_poses * L;      // links in this motion

    uint32_t box_tests = 0;                     // this thread's box tests
    uint32_t cdq = 0;                           // links checked by the whole block
    uint32_t hit = 0xFFFFFFFF;                  // first link that hit (pose * L + link)

    // Hit check is in the loop condition so we can skip break (Vortex bug).
    for (uint32_t start = 0; start < total && hit == 0xFFFFFFFF; start += G) {
        uint32_t i = start + t;
        bool my_hit = false;
        if (i < total)
            my_hit = check_link(obbs[motion.first_pose * L + i], obstacles, arg->num_obstacles, box_tests);

        // Links checked this step: G, or fewer on the last step
        cdq += (total - start < G) ? (total - start) : G;

        // Bit t is set if thread t hit. Lowest bit = first link in order.
        uint32_t hits = (uint32_t)vx_vote_ballot(my_hit);
        if (hits != 0)
            hit = start + __builtin_ctz(hits);
    }

    // Add up the box tests of all threads in the warp
    uint32_t* counts = reinterpret_cast<uint32_t*>(__local_mem());
    counts[threadIdx.x] = box_tests;
    __syncthreads();

    if (t == 0 && m < arg->num_motions) {
        result_t r = {0, cdq, 0, 0xFFFFFFFF, 0xFFFFFFFF};
        for (uint32_t j = 0; j < G; j++)
            r.box_tests += counts[w * G + j];
        if (hit != 0xFFFFFFFF) {
            r.collided = 1;
            r.hit_pose = hit / L;
            r.hit_link = hit % L;
        }
        results[m] = r;
    }
}
