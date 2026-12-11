ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := rtu_obb_walker

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)
SIMX_DIR := $(VORTEX_HOME)/sim/simx
ROBOTICS_DIR := $(VORTEX_HOME)/tests/robotics

# The reference is SimX's OBBWalker itself, so the RTU config must match both sides.
CONFIGS += -DSIMULATION -DVX_CFG_EXT_RTU_ENABLE -DVX_CFG_RTU_BVH_WIDTH=4

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(SIMX_DIR) -I$(SIMX_DIR)/rtu -I$(SIM_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
CXXFLAGS += -I$(ROBOTICS_DIR)/shared
# SimX's SAT test (box_test.h) is unfused on x86-64, and the RTL rounds every
# product and sum the same way. Keep the compiler from fusing a*b+c into an FMA
# (GCC does by default on AArch64), or the reference stops matching SimX.
CXXFLAGS += -ffp-contract=off

SRCS += $(SIMX_DIR)/rtu/rtu_walker.cpp
SRCS += $(SIMX_DIR)/rtu/rtu_isect.cpp
SRCS += $(SIMX_DIR)/rtu/rtu_classifier.cpp
SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv $(RTL_DIR)/rtu/VX_rtu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces
RTL_INCLUDE += -I$(RTL_DIR)/fpu -I$(RTL_DIR)/rtu

VL_FLAGS += -I$(ROOT_DIR)/hw

TOP := VX_rtu_obb_walker

include ../common.mk
