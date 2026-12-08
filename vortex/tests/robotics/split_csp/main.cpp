#include "../shared/host.h"
#include "../shared/types.h"
#include "../shared/box_test.h"

namespace {
// CPU version of the kernel: one result per question.
// Same order as naive, but G links are checked at a time (one per GPU thread).
// A step always finishes all G checks, then stops if any of them hit.
std::vector<result_t> check_cpu(uint32_t G) {
    std::vector<result_t> out(header.num_motions);
    uint32_t L = header.links_per_pose;

    // Looping over motions/questions
    for (uint32_t m = 0; m < header.num_motions; ++m) {
        result_t r = {0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF};
        const motion_t& motion = motions[m];
        uint32_t total = motion.num_poses * L;

        // Looping over steps of G links
        for (uint32_t start = 0; start < total && !r.collided; start += G) {
            uint32_t first_hit = 0xFFFFFFFF;
            // Looping over the G links of this step (one per GPU thread)
            for (uint32_t t = 0; t < G; ++t) {
                uint32_t i = start + t;
                if (i < total) {
                    const obb_t& link = obbs[motion.first_pose * L + i];
                    r.cdq_count++;
                    bool hit = check_link(link, obstacles.data(), header.num_obstacles, r.box_tests);
                    if (hit && first_hit == 0xFFFFFFFF)
                        first_hit = i;
                }
            }
            if (first_hit != 0xFFFFFFFF) {
                r.collided = 1;
                r.hit_pose = first_hit / L;
                r.hit_link = first_hit % L;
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
    // Reorder to match CSP order
    csp_rearrange(obbs, labels, motions, header.links_per_pose);
    std::printf("motions=%u poses=%u obstacles=%u\n",
                header.num_motions, header.num_poses, header.num_obstacles);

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

    uint64_t cores, warps, threads;
    CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES,   &cores));
    CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS,   &warps));
    CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &threads));

    // One block = 4 warps (whole core), like naive. Each warp splits one motion's links.
    const uint32_t num_motions = header.num_motions;

    // Run CPU version (G = threads per warp = links checked per step)
    std::vector<result_t> expected = check_cpu(threads);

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

    // Kernel arguments: GPU buffer addresses + sizes
    kernel_arg_t kernel_arg{};
    kernel_arg.num_motions = num_motions;
    kernel_arg.links_per_pose = header.links_per_pose;
    kernel_arg.num_obstacles = header.num_obstacles;
    CHECK(vx_buffer_address(obb_buf, &kernel_arg.obb_addr));
    CHECK(vx_buffer_address(obstacle_buf, &kernel_arg.obstacle_addr));
    CHECK(vx_buffer_address(motion_buf, &kernel_arg.motion_addr));
    CHECK(vx_buffer_address(result_buf, &kernel_arg.result_addr));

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
    li.grid_dim[0] = (num_motions + warps - 1) / warps;
    li.block_dim[0] = warps * threads;
    li.lmem_size = warps * threads * sizeof(uint32_t);    // one box test count per thread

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
    uint32_t extras = 0;
    uint32_t misses = 0;
    check_labels(actual, num_motions, errors, misses, extras);

    print_result(total_cdq, total_box_tests, misses, extras, cores, warps, threads);

    // Free GPU resources
    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(result_buf);
    vx_buffer_release(motion_buf);
    vx_buffer_release(obstacle_buf);
    vx_buffer_release(obb_buf);
    vx_kernel_release(kern);
    vx_module_release(mod);
    vx_queue_release(q);
    vx_device_dump_perf(dev, stdout);
    vx_device_release(dev);

    return finish(errors, extras, num_motions);
}