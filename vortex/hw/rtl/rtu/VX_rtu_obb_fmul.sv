// OBB-query SAT datapath: one F32 multiply, y = a * b.
//
// A soft VX_fma_unit tied to MUL (the core gives the IEEE product sign, e.g.
// (+0)*(-0) = -0), so synthesis prunes the addend path. Round-to-nearest-even,
// subnormals flushed. Latency = LATENCY cycles, fully pipelined.

`include "VX_define.vh"

module VX_rtu_obb_fmul import VX_gpu_pkg::*, VX_fpu_pkg::*; #(
    parameter LATENCY = 8
) (
    input  wire        clk,
    input  wire        reset,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output wire [31:0] y
);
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
        .op_type (INST_FPU_MUL),
        .fmt     (INST_FMT_BITS'(2'b00)),
        .frm     (INST_FRM_RNE),
        .dataa   (a),
        .datab   (b),
        .datac   ('0),
        .result  (y),
        `UNUSED_PIN (fflags)
    );

endmodule
