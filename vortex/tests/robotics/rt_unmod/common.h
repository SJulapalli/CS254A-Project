#ifndef _RT_UNMOD_COMMON_H_
#define _RT_UNMOD_COMMON_H_

#include "../shared/types.h"

#define RT_TMAX 1e-6f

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

static_assert(sizeof(rt_scene_header_t) == 16, "rt_scene_header_t layout");
static_assert(sizeof(rt_leaf_header_t)  == 16, "rt_leaf_header_t layout");
static_assert(sizeof(rt_proc_box_t)  == 24, "rt_proc_box_t layout");

#endif