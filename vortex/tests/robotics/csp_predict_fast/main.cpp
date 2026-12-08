#include "../shared/host.h"
#include "../shared/predict_fast.h"

namespace {
// CPU version of the kernel: checks one motion at a time.
std::vector<result_t> check_cpu() {
    std::vector<result_t> out(header.num_motions);
    std::vector<uint8_t> table(2 * CHT_SIZE, 0);

    for (uint32_t m = 0; m < header.num_motions; m++)
        out[m] = predict_motion(motions[m], obbs.data(), header.links_per_pose,
                                obstacles.data(), header.num_obstacles, table.data());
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

    // Run CPU version
    std::vector<result_t> expected = check_cpu();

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
    
    vx_buffer_h table_buf = nullptr;
    CHECK(vx_buffer_create(dev, 2 * CHT_SIZE, VX_MEM_READ_WRITE, &table_buf));

    // Load the compiled kernel and get its entry point
    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    // Kernel arguments: GPU buffer addresses + sizes
    predict_arg_t kernel_arg{};
    kernel_arg.base.num_motions = num_motions;
    kernel_arg.base.links_per_pose = header.links_per_pose;
    kernel_arg.base.num_obstacles = header.num_obstacles;
    CHECK(vx_buffer_address(obb_buf, &kernel_arg.base.obb_addr));
    CHECK(vx_buffer_address(obstacle_buf, &kernel_arg.base.obstacle_addr));
    CHECK(vx_buffer_address(motion_buf, &kernel_arg.base.motion_addr));
    CHECK(vx_buffer_address(result_buf, &kernel_arg.base.result_addr));
    CHECK(vx_buffer_address(table_buf, &kernel_arg.table_addr));

    // CPU side to store GPU results
    std::vector<result_t> actual(num_motions);

    // Copy the data from CPU to GPU
    CHECK(vx_enqueue_write(q, obb_buf, 0, obbs.data(), obb_bytes, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, obstacle_buf, 0, obstacles.data(), obstacle_bytes, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, motion_buf, 0, motions.data(), motion_bytes, 0, nullptr, nullptr));
    std::vector<uint8_t> zeros(2 * CHT_SIZE, 0);
    CHECK(vx_enqueue_write(q, table_buf, 0, zeros.data(), 2 * CHT_SIZE, 0, nullptr, nullptr));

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
        if (a.collided != e.collided) {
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
    std::printf("TOTALS: cdq=%lu box_tests=%lu\n",
                (unsigned long)total_cdq, (unsigned long)total_box_tests);

    uint32_t extras = 0;
    uint32_t misses = 0;
    check_labels(actual, num_motions, errors, misses, extras);
    
    print_result(total_cdq, total_box_tests, misses, extras, cores, warps, threads);

    // Free GPU resources
    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(result_buf);
    vx_buffer_release(table_buf);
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