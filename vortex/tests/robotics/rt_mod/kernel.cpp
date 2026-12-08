#include <vx_spawn2.h>
#include "common.h"
// #include "../shared/box_test.h"
#include <math.h>
#include <vx_raytrace.h>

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
    auto motions   = reinterpret_cast<const motion_t*>(arg->base.motion_addr);
    auto results   = reinterpret_cast<result_t*>(arg->base.result_addr);

    uint32_t L = arg->base.links_per_pose;
    // uint32_t num_obstacles = arg->base.num_obstacles;

    // This is the thread's question number
    uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    // These are extra threads on the last block that is not tasked with a question.
    if (m >= arg->base.num_motions) return;
    
    uintptr_t scene = arg->scene_addr;

    motion_t motion = motions[m];
    result_t r = {0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF};

    // Same loops as check_cpu in main.cpp
    // Looping over each pose in the motion
    for (uint32_t p = 0; p < motion.num_poses && !r.collided; ++p) {
        uint32_t pose = motion.first_pose + p;
        // Looping over eeach link in the pose
        for (uint32_t k = 0; k < L && !r.collided; ++k) {
            // const obb_t& link = obbs[pose * L + k];
            r.cdq_count++;

            if (check_obb_rt(pose * L + k, scene, arg->base.obb_addr)) {
                r.collided = 1;
                r.hit_pose = p;
                r.hit_link = k;
            }
        }
    }

    results[m] = r;
}