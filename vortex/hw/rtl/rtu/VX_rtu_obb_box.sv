// OBB-query box former: the AABB (center, half extent) a SAT test runs against.
//
// Internal-node child (raw = 0), as SimX's OBBWalker rebuilds it from the
// CW-BVH4 node's quantized corners:
//   min = origin + qmin * 2^exp,   max = origin + qmax * 2^exp
//   center = 0.5f * (min + max),   half = 0.5f * (max - min)
// Leaf obstacle record (raw = 1): the exact aabb_t is passed through the same
// adders as x + -0 / x - +0 (exact for every x), so both kinds share one
// pipeline and stay in order. Latency = 2 * LATENCY.

`include "VX_define.vh"

module VX_rtu_obb_box #(
    parameter LATENCY   = 8,
    parameter TAG_WIDTH = 1
) (
    input  wire                 clk,
    input  wire                 reset,
    input  wire                 valid_in,
    input  wire [TAG_WIDTH-1:0] tag_in,
    input  wire                 raw,
    // internal-node child
    input  wire [2:0][31:0]     origin,
    input  wire [2:0][7:0]      exp,
    input  wire [2:0][7:0]      qmin,
    input  wire [2:0][7:0]      qmax,
    // leaf obstacle record
    input  wire [2:0][31:0]     rec_c,
    input  wire [2:0][31:0]     rec_h,

    output wire                 valid_out,
    output wire [TAG_WIDTH-1:0] tag_out,
    output wire [2:0][31:0]     box_c,
    output wire [2:0][31:0]     box_h
);
    localparam [31:0] F32_PINF = 32'h7F800000;
    localparam [31:0] F32_NEG0 = 32'h80000000;

    // q * 2^e for an 8-bit q and an int8 e, as rtu::quant_corner rounds it:
    // exact, +inf past the range, 0 below FLT_MIN (subnormals flush).
    function automatic logic [31:0] q_scale(input logic [7:0] q, input logic [7:0] e);
        logic [2:0]  msb;
        logic [6:0]  frac;
        logic signed [9:0] be;
        if (q == 8'd0) begin
            q_scale = 32'd0;
        end else begin
            msb = 3'd0;
            for (integer b = 0; b < 8; ++b) begin
                if (q[b]) begin
                    msb = b[2:0];
                end
            end
            frac = 7'(q << (3'd7 - msb));
            be = 10'sd127 + 10'(msb) + 10'($signed(e));
            if (be >= 10'sd255) begin
                q_scale = F32_PINF;
            end else if (be <= 10'sd0) begin
                q_scale = 32'd0;
            end else begin
                q_scale = {1'b0, be[7:0], frac, 16'd0};
            end
        end
    endfunction

    // 0.5f * x: an exponent decrement (exact), flushing a subnormal result
    function automatic logic [31:0] f32_half(input logic [31:0] x);
        if (x[30:23] == 8'hff) begin
            f32_half = x;
        end else if (x[30:23] <= 8'd1) begin
            f32_half = {x[31], 31'd0};
        end else begin
            f32_half = {x[31], x[30:23] - 8'd1, x[22:0]};
        end
    endfunction

    wire raw_s2, raw_s3;
    VX_shift_register #(
        .DATAW (1),
        .DEPTH (LATENCY)
    ) sr_raw2 (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  (raw),
        .data_out (raw_s2)
    );
    VX_shift_register #(
        .DATAW (1),
        .DEPTH (LATENCY)
    ) sr_raw3 (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  (raw_s2),
        .data_out (raw_s3)
    );

    wire [2:0][31:0] mn, mx, sum, dif;
    for (genvar a = 0; a < 3; ++a) begin : g_axis
        // stage 1: the child corners (or the record, passed through)
        VX_rtu_obb_fadd #(
            .LATENCY (LATENCY)
        ) add_mn (
            .clk   (clk),
            .reset (reset),
            .a     (raw ? rec_c[a] : origin[a]),
            .b     (raw ? F32_NEG0 : q_scale(qmin[a], exp[a])),
            .y     (mn[a])
        );
        VX_rtu_obb_fadd #(
            .LATENCY (LATENCY)
        ) add_mx (
            .clk   (clk),
            .reset (reset),
            .a     (raw ? rec_h[a] : origin[a]),
            .b     (raw ? F32_NEG0 : q_scale(qmax[a], exp[a])),
            .y     (mx[a])
        );
        // stage 2: min + max and max - min (or pass-through)
        VX_rtu_obb_fadd #(
            .LATENCY (LATENCY)
        ) add_sum (
            .clk   (clk),
            .reset (reset),
            .a     (mn[a]),
            .b     (raw_s2 ? F32_NEG0 : mx[a]),
            .y     (sum[a])
        );
        VX_rtu_obb_fadd #(
            .LATENCY (LATENCY),
            .SUB     (1)
        ) sub_dif (
            .clk   (clk),
            .reset (reset),
            .a     (mx[a]),
            .b     (raw_s2 ? 32'd0 : mn[a]),
            .y     (dif[a])
        );
        assign box_c[a] = raw_s3 ? sum[a] : f32_half(sum[a]);
        assign box_h[a] = raw_s3 ? dif[a] : f32_half(dif[a]);
    end

    VX_shift_register #(
        .DATAW  (1 + TAG_WIDTH),
        .RESETW (1),
        .DEPTH  (2 * LATENCY)
    ) sr_tag (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({valid_in, tag_in}),
        .data_out ({valid_out, tag_out})
    );

endmodule
