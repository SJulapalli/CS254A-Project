#include <vx_spawn2.h>
#include "../shared/predict_fast.h"


__kernel void kernel_main(predict_arg_t* __UNIFORM__ arg) {
    // Parse inputs
    auto obbs      = reinterpret_cast<const obb_t*>(arg->base.obb_addr);
    auto obstacles = reinterpret_cast<const aabb_t*>(arg->base.obstacle_addr);
    auto motions   = reinterpret_cast<const motion_t*>(arg->base.motion_addr);
    auto results   = reinterpret_cast<result_t*>(arg->base.result_addr);
    // Shared by all threads.
    auto table     = reinterpret_cast<uint8_t*>(arg->table_addr);

    // This is the thread's question number
    uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    // These are extra threads on the last block that is not tasked with a question.
    if (m >= arg->base.num_motions) return;

    results[m] = predict_motion(motions[m], obbs, arg->base.links_per_pose,
                                obstacles, arg->base.num_obstacles, table);
}