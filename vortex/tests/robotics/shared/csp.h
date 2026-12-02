#ifndef _CSP_H_
#define _CSP_H_

#include "../shared/types.h"
#include "../shared/box_test.h"
#include <vector>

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

#endif