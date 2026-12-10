ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := rt_mod_csp_split

SRC_DIR := $(VORTEX_HOME)/tests/robotics/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?= -f $(SRC_DIR)/../test_data/data_2000.bin

SHARED  := $(VORTEX_HOME)/tests/robotics/shared
VX_HDRS := $(wildcard $(SHARED)/*.h) $(wildcard $(SRC_DIR)/*.h)
HDRS    := $(VX_HDRS)

CONFIGS := $(if $(findstring -DVX_CFG_EXT_RTU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_RTU_ENABLE)
# CW-BVH4 scene -> build the RTU as a CW-BVH4 walker.
CONFIGS += -DVX_CFG_RTU_BVH_WIDTH=4

KERNEL_LIB := vortex2

include ../common.mk