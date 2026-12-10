#ifndef _RT_MOD_COMMON_H_
#define _RT_MOD_COMMON_H_

#include "../shared/types.h"

#define RT_TMAX 1e-6f
#define RT_QUANT_PAD 1e-4f
#define LEAF_SIZE 4 // must be between 1 and 255
typedef struct {
    kernel_arg_t base;
    uint64_t     scene_addr;
} rt_kernel_arg_t;

static_assert(sizeof(rt_kernel_arg_t) == 56, "rt_kernel_arg_t layout");

typedef struct {
    uint32_t root_offset;
    uint32_t kind;
    uint32_t bytes;
    uint32_t leaf_count;
} rt_scene_header_t;

typedef struct {
    uint32_t kind_count;
    uint32_t geometry_index;
    uint32_t flags;
    uint32_t prim_base;
} rt_leaf_header_t;

typedef struct {
    float min[3];
    float max[3];
} rt_proc_box_t;

typedef struct {
    uint32_t kind;
    float origin[3];
    int8_t exp[3];
    uint8_t pad0;
    uint32_t child_offsets[4];
    uint8_t qmin[4][3];
    uint8_t qmax[4][3];
    uint8_t pad1[4];
} rt_bvh4_node_t;

// Padded OBB for use by the RTU OBB query, padded to fit cache lines.
typedef struct {
    obb_t obb;
    float pad;
} rt_obb_t;
static_assert(sizeof(rt_obb_t) == 64, "rt_obb_t layout");


static_assert(sizeof(rt_scene_header_t) == 16, "rt_scene_header_t layout");
static_assert(sizeof(rt_leaf_header_t)  == 16, "rt_leaf_header_t layout");
static_assert(sizeof(rt_proc_box_t)  == 24, "rt_proc_box_t layout");
static_assert(sizeof(rt_bvh4_node_t)  == 64, "rt_bvh4_node_t layout");

#endif