#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_raytrace.h>
#include "common.h"

static inline bool check_obb_rt(uint32_t obb_index, uintptr_t scene, uintptr_t obbs_padded) {
    // ray holds the lane's OBB index as a float in tmin, rest of fields are unused.
    vx_ray_t ray = {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, (float)obb_index, 0.f};
    vx_hit_t hit;

    uint32_t trace = vx_rt_wtrace(scene, obbs_padded, VX_RT_FLAG_OBB_QUERY, 0xff, &ray);

    return vx_rt_wait(trace, &hit) == VX_RT_STS_DONE_HIT;
}

__kernel void kernel_main(rt_kernel_arg_t* __UNIFORM__ arg) {
    // Parse inputs
    // auto obbs      = reinterpret_cast<const obb_t*>(arg->base.obb_addr);
    // auto obstacles = reinterpret_cast<const aabb_t*>(arg->base.obstacle_addr);
    auto motions = reinterpret_cast<const motion_t*>(arg->base.motion_addr);
    auto results = reinterpret_cast<result_t*>(arg->base.result_addr);
    
    uint32_t L = arg->base.links_per_pose;
    uintptr_t scene = arg->scene_addr;

    uint32_t G = vx_num_threads();          // threads per warp = links per step
    uint32_t W = blockDim.x / G;            // warps per block
    uint32_t w = threadIdx.x / G;           // this thread's warp in the block
    uint32_t t = threadIdx.x % G;           // this thread's slot in each step
    uint32_t m = blockIdx.x * W + w;        // motion of this warp

    // Warps past the last motion get no links
    motion_t motion = {0, 0};
    if (m < arg->base.num_motions)
        motion = motions[m];
    uint32_t total = motion.num_poses * L;

    uint32_t cdq = 0;
    uint32_t hit = 0xFFFFFFFF;

    // Hit check is in the loop condition so we can skip break (Vortex bug).
    for (uint32_t start = 0; start < total && hit == 0xFFFFFFFF; start += G) {
        uint32_t i = start + t;
        bool my_hit = false;
        if (i < total)
            my_hit = check_obb_rt(motion.first_pose * L + i, scene, arg->base.obb_addr);

        // Links checked this step: G, or fewer on the last step
        cdq += (total - start < G) ? (total - start) : G;

        // Bit t is set if thread t hit. Lowest bit = first link in order.
        uint32_t hits = (uint32_t)vx_vote_ballot(my_hit);
        if (hits != 0)
            hit = start + __builtin_ctz(hits);
    }

    if (t == 0 && m < arg->base.num_motions) {
        result_t r = {0, cdq, 0, 0xFFFFFFFF, 0xFFFFFFFF};
        if (hit != 0xFFFFFFFF) {
            r.collided = 1;
            r.hit_pose = hit / L;
            r.hit_link = hit % L;
        }
        results[m] = r;
    }
}
