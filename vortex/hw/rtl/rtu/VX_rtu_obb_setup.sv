// OBB-query per-query setup: hoists the OBB-only term of every SAT axis.
//
// box_test.h's gap_along(L, obb, box) tests  |d.L| > reachA + reachB, where
//   reachB = (h0*|axis0.L| + h1*|axis1.L|) + h2*|axis2.L|
// depends only on the OBB, never on the box. SimX recomputes it in every test;
// hardware computes it once per query, for all 15 axes, in exactly the same
// operation order, so the per-box datapath (VX_rtu_obb_sat_pe) still rounds
// bit-for-bit like SimX:
//   E[i]    world face axis   L = e_i
//   G[k]    OBB face axis     L = axis_k
//   H[i][j] edge axis         L = cross(e_i, axis_j)
//
// Two dot3 units: dot A streams x_j = |axis_j . L| (one (axis, j) per cycle,
// 45 issues), dot B folds each axis's three x_j with the half extents.
// Latency ~ 45 + 6*LATENCY cycles; it overlaps the header/root-node fetches.

`include "VX_define.vh"

module VX_rtu_obb_setup #(
    parameter LATENCY = 8
) (
    input  wire                  clk,
    input  wire                  reset,
    input  wire                  start,   // h/R valid; held until the next start
    input  wire [2:0][31:0]      h,       // OBB half extents
    input  wire [2:0][2:0][31:0] R,       // R[j][c]: OBB axis j, world component c
    output wire                  done,    // E/G/H valid (level, cleared by start)
    output wire [2:0][31:0]      E,
    output wire [2:0][31:0]      G,
    output wire [2:0][2:0][31:0] H
);
    localparam NITEMS  = 15;
    localparam DOT_LAT = 3 * LATENCY;
    localparam [31:0] F32_ONE = 32'h3f800000;

    function automatic logic [31:0] fneg(input logic [31:0] x);
        fneg = {~x[31], x[30:0]};
    endfunction

    function automatic logic [31:0] fabs32(input logic [31:0] x);
        fabs32 = x & 32'h7fffffff;
    endfunction

    // ── the 15 axis vectors L as box_test.h forms them ({L2, L1, L0}) ──
    wire [NITEMS-1:0][2:0][31:0] vtab;
    for (genvar i = 0; i < 3; ++i) begin : g_world
        for (genvar c = 0; c < 3; ++c) begin : g_c
            assign vtab[i][c] = (c == i) ? F32_ONE : 32'd0;
        end
    end
    for (genvar k = 0; k < 3; ++k) begin : g_obb_axis
        assign vtab[3 + k] = R[k];
    end
    // cross(e_i, v): (0, -v2, v1), (v2, 0, -v0), (-v1, v0, 0). Products with
    // the unit vector's 1/0 entries are exact; the sign of the zero component
    // never reaches a result, which only ever uses |axis . L|.
    for (genvar j = 0; j < 3; ++j) begin : g_edge
        assign vtab[6 + 0 + j] = {R[j][1],       fneg(R[j][2]), 32'd0};
        assign vtab[6 + 3 + j] = {fneg(R[j][0]), 32'd0,         R[j][2]};
        assign vtab[6 + 6 + j] = {32'd0,         R[j][0],       fneg(R[j][1])};
    end

    // ── dot A: one (axis item, OBB axis j) per cycle ──────────────────
    reg       active_r;
    reg [3:0] item_r;
    reg [1:0] ax_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            active_r <= 1'b0;
            item_r   <= '0;
            ax_r     <= '0;
        end else if (start) begin
            active_r <= 1'b1;
            item_r   <= '0;
            ax_r     <= '0;
        end else if (active_r) begin
            if (ax_r == 2'd2) begin
                ax_r <= '0;
                if (item_r == 4'(NITEMS - 1)) begin
                    active_r <= 1'b0;
                end else begin
                    item_r <= item_r + 4'd1;
                end
            end else begin
                ax_r <= ax_r + 2'd1;
            end
        end
    end

    wire [31:0] xa;
    VX_rtu_obb_dot3 #(
        .LATENCY (LATENCY)
    ) dot_a (
        .clk   (clk),
        .reset (reset),
        .u     (R[ax_r]),
        .v     (vtab[item_r]),
        .y     (xa)
    );

    wire       a_valid;
    wire [3:0] a_item;
    wire [1:0] a_ax;
    VX_shift_register #(
        .DATAW  (1 + 4 + 2),
        .RESETW (1),
        .DEPTH  (DOT_LAT)
    ) sr_a (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({active_r && !start, item_r, ax_r}),
        .data_out ({a_valid, a_item, a_ax})
    );

    // ── collect x0..x2, then dot B: (h0*x0 + h1*x1) + h2*x2 ──────────
    reg [31:0] x0_r, x1_r;
    always_ff @(posedge clk) begin
        if (a_valid && (a_ax == 2'd0)) begin
            x0_r <= fabs32(xa);
        end
        if (a_valid && (a_ax == 2'd1)) begin
            x1_r <= fabs32(xa);
        end
    end

    wire b_issue = a_valid && (a_ax == 2'd2);

    wire [31:0] yb;
    VX_rtu_obb_dot3 #(
        .LATENCY (LATENCY)
    ) dot_b (
        .clk   (clk),
        .reset (reset),
        .u     (h),
        .v     ({fabs32(xa), x1_r, x0_r}),
        .y     (yb)
    );

    wire       b_valid;
    wire [3:0] b_item;
    VX_shift_register #(
        .DATAW  (1 + 4),
        .RESETW (1),
        .DEPTH  (DOT_LAT)
    ) sr_b (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({b_issue, a_item}),
        .data_out ({b_valid, b_item})
    );

    // ── results ───────────────────────────────────────────────────────
    reg [NITEMS-1:0][31:0] out_r;
    reg [3:0]              nout_r;
    reg                    done_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            nout_r <= '0;
            done_r <= 1'b0;
        end else if (start) begin
            nout_r <= '0;
            done_r <= 1'b0;
        end else if (b_valid) begin
            nout_r <= nout_r + 4'd1;
            if (nout_r == 4'(NITEMS - 1)) begin
                done_r <= 1'b1;
            end
        end
    end
    always_ff @(posedge clk) begin
        if (b_valid) begin
            out_r[b_item] <= yb;
        end
    end

    assign done = done_r;
    for (genvar i = 0; i < 3; ++i) begin : g_out
        assign E[i] = out_r[i];
        assign G[i] = out_r[3 + i];
        for (genvar j = 0; j < 3; ++j) begin : g_h
            assign H[i][j] = out_r[6 + 3*i + j];
        end
    end

endmodule
