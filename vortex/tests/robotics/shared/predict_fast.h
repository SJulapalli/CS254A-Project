#ifndef _PREDICT_FAST_H_
#define _PREDICT_FAST_H_


#include "../shared/types.h"
#include "../shared/box_test.h"


// Constants taking from paper
#define CHT_SIZE                4096      // Collision History Table size (paper's CHTSIZE) 16^3, 4 bits per axis
#define QNONCOLL_SIZE           56        // waiting queue length (paper's QNONCOLL)
#define NONCOLL_UPDATE_EVERY    8         // update NONCOLL on 1 of every 8 free checks

// Workspace box for the hash: iiwa shoulder at z = 0.36 m, full reach 0.946 m
// Taken from ../robots.py
#define CHT_X_MIN  -0.946
#define CHT_X_MAX   0.946
#define CHT_Y_MIN  -0.946
#define CHT_Y_MAX   0.946
#define CHT_Z_MIN  -0.586   // 0.36 - 0.946
#define CHT_Z_MAX   1.306   // 0.36 + 0.946

// Overhead study: 0 = queue only, 1 = + table reads, 2 = + table updates, 3 = full prediction
#define PRED_MODE 3


// Kernel argument
typedef struct {
    kernel_arg_t base;
    uint64_t     table_addr;
} predict_arg_t;

static_assert(sizeof(predict_arg_t) == 56, "predict_arg_t layout");

// One waiting link in the queue
typedef struct {
    uint32_t pose;
    uint32_t link;
    uint32_t idx;       // CHT index, so the link is hashed only once
} queue_entry_t;

static_assert(sizeof(queue_entry_t) == 12, "queue_entry  _t layout");

// Take Link Center and return the CHT index (0-4095)
// Table is 16x16x16 and we take the first 4 bits (16 values) of each axis.
static inline uint32_t cht_index(const float* c) {
    uint32_t idx = 0;
    
    float low[3] = {CHT_X_MIN, CHT_Y_MIN, CHT_Z_MIN};
    // 16 / (high - low), worked out at compile time so the loop multiplies instead of divides
    float scale[3] = {16 / (CHT_X_MAX - CHT_X_MIN), 16 / (CHT_Y_MAX - CHT_Y_MIN), 16 / (CHT_Z_MAX - CHT_Z_MIN)};

    // Over each axis
    for (int i = 0; i < 3; i++) {
        // Map each float to bins 0-15
        int b = (int) ((c[i] - low[i]) * scale[i]);

        // Should not happen but just in case it goes out of bounds, force it to bins 0-15
        if (b < 0) b = 0;
        if (b > 15) b = 15;

        // Add these 4 bits to idx
        idx = idx * 16 + b;
    }
    
    return idx;
}


// Return collision if COLL > NONCOLL
// table[2*idx] = COLL, table[2*idx+1] = NONCOLL
static inline bool cht_predict(const uint8_t* table, uint32_t idx) {
    // Read both counters in one 16-bit load (little endian: low byte = COLL, high byte = NONCOLL)
    uint16_t both;
    __builtin_memcpy(&both, &table[2 * idx], 2);
    return (both & 0xFF) > (both >> 8);
}


// Check one link to see if there is a collision.
// Update the collision history table (COLL++ if collision, NONCOLL++ once every NONCOLL_UPDATE_EVERY if free)
static inline bool check_and_update(const obb_t& link, uint32_t idx, const aabb_t* obstacles, uint32_t num_obstacles,
                                    uint8_t* table, uint32_t& free_count, result_t& r) {
    r.cdq_count++;
    bool collision = check_link(link, obstacles, num_obstacles, r.box_tests);

#if PRED_MODE >= 2
    if (collision) {
        // COLL
        if (table[2 * idx] < 15) table[2 * idx]++;
    } else {
        // NONCOLL
        free_count++;
        if (free_count % NONCOLL_UPDATE_EVERY == 0 && table[2 * idx + 1] < 15)
            table[2 * idx + 1]++;
    }
#else
    (void)idx; (void)table; (void)free_count;
#endif
    return collision;
}


// Check every link in the queue until a collision is found.
static inline void drain_queue(const queue_entry_t* queue, uint32_t& queue_len, const motion_t& motion,
                               const obb_t* obbs, uint32_t L,
                               const aabb_t* obstacles, uint32_t num_obstacles,
                               uint8_t* table, uint32_t& free_count, result_t& r) {
    // Moving the !r.collided here means we can skip break and work around the Vortex bug.
    for (uint32_t i = 0; i < queue_len && !r.collided; i++) {
        uint32_t p = queue[i].pose;
        uint32_t k = queue[i].link;
        if (check_and_update(obbs[(motion.first_pose + p) * L + k], queue[i].idx, obstacles, num_obstacles,
                             table, free_count, r)) {
            r.collided = 1;
            r.hit_pose = p;
            r.hit_link = k;
        }
    }
    queue_len = 0;
}


// Check one motion with collision prediction.
// Predicted collision: check now. Predicted free: wait in the queue.
// Queue is checked when full or when the motion's poses run out.
static inline result_t predict_motion(const motion_t& motion, const obb_t* obbs, uint32_t L,
                                      const aabb_t* obstacles, uint32_t num_obstacles,
                                      uint8_t* table) {
    result_t r = {0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF};
    queue_entry_t queue[QNONCOLL_SIZE];
    uint32_t queue_len = 0;             // Number of links in the queue
    uint32_t free_count = 0;            // Free checks so far (for NONCOLL updates)

    for (uint32_t p = 0; p < motion.num_poses && !r.collided; p++) {
        for (uint32_t k = 0; k < L && !r.collided; k++) {
            const obb_t& link = obbs[(motion.first_pose + p) * L + k];

            bool predicted = false;
            uint32_t idx = 0;
#if PRED_MODE >= 1
            idx = cht_index(link.center);       // hash once, reused below and in the queue
            volatile bool read = cht_predict(table, idx);
            if (PRED_MODE == 3) predicted = read;
#endif
            if (predicted) {
                // Predicted collision: check now
                if (check_and_update(link, idx, obstacles, num_obstacles, table, free_count, r)) {
                    r.collided = 1;
                    r.hit_pose = p;
                    r.hit_link = k;
                }
            }
            else {
                // Predicted free: wait
                queue[queue_len] = queue_entry_t{p, k, idx};
                queue_len++;
            }

            // Queue full: check everything in it
            if (queue_len == QNONCOLL_SIZE)
                drain_queue(queue, queue_len, motion, obbs, L, obstacles, num_obstacles, table, free_count, r);
        }
    }

    // Poses ran out: check whatever is still waiting
    drain_queue(queue, queue_len, motion, obbs, L, obstacles, num_obstacles, table, free_count, r);
    return r;
}

#endif