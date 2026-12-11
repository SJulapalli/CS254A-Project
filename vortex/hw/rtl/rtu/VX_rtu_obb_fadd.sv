// OBB-query SAT datapath: one F32 add (SUB=0: a + b) or subtract (SUB=1: a - b).
//
// A soft VX_fma_unit with its opcode tied off, the same FP core the RTU's box
// and triangle PEs use, so the SAT unit's area is comparable to theirs. The op
// is a constant, so synthesis prunes the multiplier array. Round-to-nearest-even,
// subnormals flushed (as in the box PE). Latency = LATENCY cycles, fully pipelined.

`include "VX_define.vh"

module VX_rtu_obb_fadd import VX_gpu_pkg::*, VX_fpu_pkg::*; #(
    parameter LATENCY = 8,
    parameter SUB     = 0
) (
    input  wire        clk,
    input  wire        reset,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output wire [31:0] y
);
    localparam [INST_FMT_BITS-1:0] FMT = (SUB != 0) ? INST_FMT_BITS'(2'b10) : INST_FMT_BITS'(2'b00);

    VX_fma_unit #(
        .USE_DSP        (`VX_CFG_RTU_USE_DSP),
        .LATENCY        (LATENCY),
        .SUBNORM_ENABLE (0),
        .EXCEPT_ENABLE  (1)
    ) fma (
        .clk     (clk),
        .reset   (reset),
        .enable  (1'b1),
        .mask    (1'b1),
        .op_type (INST_FPU_ADD),
        .fmt     (FMT),
        .frm     (INST_FRM_RNE),
        .dataa   (a),
        .datab   (b),
        .datac   ('0),
        .result  (y),
        `UNUSED_PIN (fflags)
    );

endmodule
