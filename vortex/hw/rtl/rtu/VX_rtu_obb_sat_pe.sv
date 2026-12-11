// OBB-query SAT PE: the 15-axis separating-axis test of box_test.h's
// obb_vs_aabb(obb, box), one box per cycle, all 15 axes evaluated in parallel
// (the parallel-axis unit SimX's cost model charges for: one pass through the
// face stage, one through the edge stage).
//
// Per axis L, gap_along tests  |d.L| > reachA + reachB  with d = obb.c - box.c,
// reachA = box.h . |L| and reachB the OBB-only term VX_rtu_obb_setup hoisted
// (E, G, H). Every operation below is the one C performs, in C's order, so the
// verdicts match SimX bit for bit (subnormals flushed, as in the box PE):
//   world face axis e_i  : d.e_i = d_i and box.h.|e_i| = h_i exactly
//   OBB face axis k      : two dot3s, d.axis_k and box.h.|axis_k|
//   edge axis e_i x axis_j: L has one exactly-zero component, so each dot
//                           product is the rounded sum of its two other terms
//
// face_sep: a face axis separates (sat_face_exit() in rtu_walker.cpp)
// edge_sep: an edge axis separates
// overlap = !face_sep && !edge_sep.            Latency = 4 * LATENCY + 1.

`include "VX_define.vh"

module VX_rtu_obb_sat_pe #(
    parameter LATENCY   = 8,
    parameter TAG_WIDTH = 1
) (
    input  wire                  clk,
    input  wire                  reset,
    input  wire                  valid_in,
    input  wire [TAG_WIDTH-1:0]  tag_in,
    input  wire [2:0][31:0]      box_c,
    input  wire [2:0][31:0]      box_h,

    // per-query OBB terms, held while tests are in flight
    input  wire [2:0][31:0]      obb_c,
    input  wire [2:0][2:0][31:0] R,       // R[j][c]: OBB axis j, world component c
    input  wire [2:0][31:0]      E,
    input  wire [2:0][31:0]      G,
    input  wire [2:0][2:0][31:0] H,       // H[i][j]: edge axis e_i x axis_j

    output wire                  valid_out,
    output wire [TAG_WIDTH-1:0]  tag_out,
    output wire                  face_sep,
    output wire                  edge_sep
);
    localparam F       = LATENCY;
    localparam PIPE    = 4 * F;            // last FP result
    localparam LAT_ALL = PIPE + 1;         // + verdict register

    function automatic logic [31:0] fneg(input logic [31:0] x);
        fneg = {~x[31], x[30:0]};
    endfunction

    function automatic logic [31:0] fabs32(input logic [31:0] x);
        fabs32 = x & 32'h7fffffff;
    endfunction

    function automatic logic f32_is_nan(input logic [31:0] a);
        f32_is_nan = (a & 32'h7fffffff) > 32'h7f800000;
    endfunction

    // monotone integer key of a non-NaN F32 (+0 and -0 share one key)
    function automatic logic [31:0] f32_key(input logic [31:0] a);
        f32_key = (a[30:0] == 31'd0) ? 32'h80000000 : (a[31] ? ~a : {1'b1, a[30:0]});
    endfunction

    // IEEE a > b; false on NaN
    function automatic logic f32_gt(input logic [31:0] a, input logic [31:0] b);
        f32_gt = !f32_is_nan(a) && !f32_is_nan(b) && (f32_key(a) > f32_key(b));
    endfunction

    // ── stage 1: d = obb.c - box.c, world-axis threshold box.h + E ────
    wire [2:0][31:0] d, thr_w;
    for (genvar k = 0; k < 3; ++k) begin : g_d
        VX_rtu_obb_fadd #(
            .LATENCY (F),
            .SUB     (1)
        ) sub_d (
            .clk   (clk),
            .reset (reset),
            .a     (obb_c[k]),
            .b     (box_c[k]),
            .y     (d[k])
        );
        VX_rtu_obb_fadd #(
            .LATENCY (F)
        ) add_thr_w (
            .clk   (clk),
            .reset (reset),
            .a     (box_h[k]),
            .b     (E[k]),
            .y     (thr_w[k])
        );
    end

    // world face axes, decided at F, held to the verdict stage
    wire [2:0] gap_w_f, gap_w;
    for (genvar i = 0; i < 3; ++i) begin : g_world
        assign gap_w_f[i] = f32_gt(fabs32(d[i]), thr_w[i]);
    end
    VX_shift_register #(
        .DATAW (3),
        .DEPTH (PIPE - F)
    ) sr_gap_w (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  (gap_w_f),
        .data_out (gap_w)
    );

    // ── OBB face axes: |d.axis_k| > box.h.|axis_k| + G_k ─────────────
    wire [2:0] gap_o;
    for (genvar k = 0; k < 3; ++k) begin : g_obb
        wire [31:0] reach_a, thr_o, dist_o;
        VX_rtu_obb_dot3 #(
            .LATENCY (F)
        ) dot_reach (
            .clk   (clk),
            .reset (reset),
            .u     (box_h),
            .v     ({fabs32(R[k][2]), fabs32(R[k][1]), fabs32(R[k][0])}),
            .y     (reach_a)
        );
        VX_rtu_obb_fadd #(
            .LATENCY (F)
        ) add_thr_o (
            .clk   (clk),
            .reset (reset),
            .a     (reach_a),
            .b     (G[k]),
            .y     (thr_o)
        );
        VX_rtu_obb_dot3 #(
            .LATENCY (F)
        ) dot_dist (
            .clk   (clk),
            .reset (reset),
            .u     (d),
            .v     (R[k]),
            .y     (dist_o)
        );
        assign gap_o[k] = f32_gt(fabs32(dist_o), thr_o);
    end

    // ── edge axes e_i x axis_j ────────────────────────────────────────
    // cross(e_i, v) has components (0, -v2, v1), (v2, 0, -v0), (-v1, v0, 0):
    // nonzero at a = IA[i] and b = IB[i]; d.L and box.h.|L| are the rounded
    // sums of the a- and b-terms (the zero term adds an exact +-0).
    wire [8:0] gap_e_f;
    for (genvar i = 0; i < 3; ++i) begin : g_ei
        localparam IA = (i == 0) ? 1 : 0;
        localparam IB = (i == 2) ? 1 : 2;
        for (genvar j = 0; j < 3; ++j) begin : g_ej
            wire [31:0] la = (i == 0) ? fneg(R[j][2]) : ((i == 1) ? R[j][2] : fneg(R[j][1]));
            wire [31:0] lb = (i == 0) ? R[j][1]       : ((i == 1) ? fneg(R[j][0]) : R[j][0]);

            wire [31:0] ra, rb, reach_e, thr_e;
            VX_rtu_obb_fmul #(
                .LATENCY (F)
            ) mul_ra (
                .clk   (clk),
                .reset (reset),
                .a     (box_h[IA]),
                .b     (fabs32(la)),
                .y     (ra)
            );
            VX_rtu_obb_fmul #(
                .LATENCY (F)
            ) mul_rb (
                .clk   (clk),
                .reset (reset),
                .a     (box_h[IB]),
                .b     (fabs32(lb)),
                .y     (rb)
            );
            VX_rtu_obb_fadd #(
                .LATENCY (F)
            ) add_reach (
                .clk   (clk),
                .reset (reset),
                .a     (ra),
                .b     (rb),
                .y     (reach_e)
            );
            VX_rtu_obb_fadd #(
                .LATENCY (F)
            ) add_thr_e (
                .clk   (clk),
                .reset (reset),
                .a     (reach_e),
                .b     (H[i][j]),
                .y     (thr_e)
            );

            wire [31:0] qa, qb, dist_e;
            VX_rtu_obb_fmul #(
                .LATENCY (F)
            ) mul_qa (
                .clk   (clk),
                .reset (reset),
                .a     (d[IA]),
                .b     (la),
                .y     (qa)
            );
            VX_rtu_obb_fmul #(
                .LATENCY (F)
            ) mul_qb (
                .clk   (clk),
                .reset (reset),
                .a     (d[IB]),
                .b     (lb),
                .y     (qb)
            );
            VX_rtu_obb_fadd #(
                .LATENCY (F)
            ) add_dist (
                .clk   (clk),
                .reset (reset),
                .a     (qa),
                .b     (qb),
                .y     (dist_e)
            );

            // thr_e lands at 3F, dist_e at 3F
            assign gap_e_f[3*i + j] = f32_gt(fabs32(dist_e), thr_e);
        end
    end

    wire [8:0] gap_e;
    VX_shift_register #(
        .DATAW (9),
        .DEPTH (PIPE - 3*F)
    ) sr_gap_e (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  (gap_e_f),
        .data_out (gap_e)
    );

    // ── verdict ───────────────────────────────────────────────────────
    reg face_r, edge_r;
    always_ff @(posedge clk) begin
        face_r <= (|gap_w) || (|gap_o);
        edge_r <= (|gap_e);
    end

    VX_shift_register #(
        .DATAW  (1 + TAG_WIDTH),
        .RESETW (1),
        .DEPTH  (LAT_ALL)
    ) sr_tag (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({valid_in, tag_in}),
        .data_out ({valid_out, tag_out})
    );

    assign face_sep = face_r;
    assign edge_sep = edge_r;

endmodule
