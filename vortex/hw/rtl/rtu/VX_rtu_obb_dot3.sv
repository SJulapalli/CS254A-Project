// OBB-query SAT datapath: 3-term dot product y = (u0*v0 + u1*v1) + u2*v2.
//
// Evaluated in exactly the order C evaluates dot() in
// tests/robotics/shared/box_test.h (unfused, left to right), so every product
// and sum rounds as SimX's SAT test does. Latency = 3 * LATENCY.

`include "VX_define.vh"

module VX_rtu_obb_dot3 #(
    parameter LATENCY = 8
) (
    input  wire             clk,
    input  wire             reset,
    input  wire [2:0][31:0] u,
    input  wire [2:0][31:0] v,
    output wire [31:0]      y
);
    wire [2:0][31:0] p;
    for (genvar i = 0; i < 3; ++i) begin : g_mul
        VX_rtu_obb_fmul #(
            .LATENCY (LATENCY)
        ) mul (
            .clk   (clk),
            .reset (reset),
            .a     (u[i]),
            .b     (v[i]),
            .y     (p[i])
        );
    end

    wire [31:0] s01;
    VX_rtu_obb_fadd #(
        .LATENCY (LATENCY)
    ) add01 (
        .clk   (clk),
        .reset (reset),
        .a     (p[0]),
        .b     (p[1]),
        .y     (s01)
    );

    // u2*v2 waits for the first sum
    wire [31:0] p2_d;
    VX_shift_register #(
        .DATAW (32),
        .DEPTH (LATENCY)
    ) sr_p2 (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  (p[2]),
        .data_out (p2_d)
    );

    VX_rtu_obb_fadd #(
        .LATENCY (LATENCY)
    ) add2 (
        .clk   (clk),
        .reset (reset),
        .a     (s01),
        .b     (p2_d),
        .y     (y)
    );

endmodule
