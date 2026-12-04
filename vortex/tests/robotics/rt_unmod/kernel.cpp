#include <vx_spawn2.h>
#include "common.h"
#include "../shared/box_test.h"
#include <math.h>
#include <vx_raytrace.h>

static inline bool check_link_rt(const obb_t& link, uintptr_t scene, const aabb_t* obstacles, uint32_t& box_tests) {
    // center, direction (any non-zero val works, doesn't matter here since the ray barely moves), tmin, tmax (small enough to basically be a point)
    vx_ray_t ray = {{link.center[0], link.center[1], link.center[2]}, {1.f, 0.f, 0.f}, 0.f, RT_TMAX};

    vx_hit_t hit;
    uint32_t action;
    // payload point and flags are set to 0, cull mask is defaulted to all on so all obstacles are checked
    uint32_t trace = vx_rt_wtrace(scene, 0, 0, 0xff, &ray);
    uint32_t status = vx_rt_wait(trace, &hit); //waits here until trace completes and returns a status

    while (vx_rt_sts_is_yield(status)) {
        action = VX_RT_CB_IGNORE;

        // Guarantees that we don't try to test an obstacle that isn't potentially hit
        if (vx_rt_sts_has_candidate(status)) {
            box_tests++;
            // If the link does actually hit the obstacle, we terminate the trace. Early stopping cond for the rtu.
            if (obb_vs_aabb(link, obstacles[hit.primitive_id])) {
                action = VX_RT_CB_TERMINATE;
            }
        }

        // If status is still ignore, the rtu checks the next candidate or return a miss if there is none. If it's terminate the rtu finishes.
        status = vx_rt_continue(trace, action, 0.f, 0, &hit);
    }

    return status == VX_RT_STS_DONE_HIT;
}

__kernel void kernel_main(rt_kernel_arg_t* __UNIFORM__ arg) {
    // Parse inputs
    auto obbs      = reinterpret_cast<const obb_t*>(arg->base.obb_addr);
    auto obstacles = reinterpret_cast<const aabb_t*>(arg->base.obstacle_addr);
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
            const obb_t& link = obbs[pose * L + k];
            r.cdq_count++;

            if (check_link_rt(link, scene, obstacles, r.box_tests)) {
                r.collided = 1;
                r.hit_pose = p;
                r.hit_link = k;
            }
        }
    }

    results[m] = r;
}