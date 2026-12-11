// OBB-query walker: an RTL replica of SimX's OBBWalker (sim/simx/rtu/rtu_walker.cpp),
// the RTU path rt_mod issues with VX_RT_FLAG_OBB_QUERY. One query (one lane's
// link OBB) walks the CW-BVH4 scene depth first and stops at the first leaf
// obstacle the OBB overlaps:
//
//   read the scene header (root offset) and the 60 B OBB at req_obb
//   push root
//   while stack not empty and no hit:
//     pop offset, read the 4 B kind word
//     internal (kind 0): read the 64 B node; SAT-test every non-empty child box
//                        (min/max rebuilt from the quantized corners); push the
//                        overlapped children so child 0 is popped first
//     leaf proc (kind 3): read the 16 B header; SAT-test the exact aabb_t
//                        records in order until the first overlap
//                        (hit, prim = prim_base + i)
//     other kinds: ignored
//
// The counters are SimX's PerfStats for the walk: bvh_nodes_fetched,
// bvh_leaves_fetched, bvh_sat_tests, bvh_sat_edge (tests no face axis
// separated) and bvh_stack_restarts (pushes made with RESTART_DEPTH entries
// already on the stack). Like SimX, the stack itself does not lose entries:
// STACK_SIZE entries are provided and rsp_overflow reports a walk that needed
// more.
//
// Datapath: VX_rtu_obb_setup hoists the OBB-only half of every SAT axis once
// per query; VX_rtu_obb_box rebuilds child boxes (or passes leaf records
// through); VX_rtu_obb_sat_pe tests one box per cycle on all 15 axes. Tests are
// issued back to back and their verdicts return in order; leaf tests issued
// past the first hit are discarded, so the counters match SimX's sequential
// loop exactly.
//
// Memory: 64 B line requests, one outstanding, into a two-line buffer; every
// scene/OBB field read is a byte window (<= 64 B) over at most two lines.

`include "VX_define.vh"

module VX_rtu_obb_walker import VX_rtu_pkg::*; #(
    parameter LATENCY       = RTU_LATENCY_FMA,
    parameter RESTART_DEPTH = RTU_STACK_DEPTH,
    parameter STACK_SIZE    = 2 * RTU_STACK_DEPTH
) (
    input  wire         clk,
    input  wire         reset,

    // query
    input  wire         req_valid,
    output wire         req_ready,
    input  wire [63:0]  req_scene,      // scene header byte address
    input  wire [63:0]  req_obb,        // OBB byte address (payload + index * 64)

    // result, held until rsp_ready
    output wire         rsp_valid,
    input  wire         rsp_ready,
    output wire         rsp_hit,
    output wire [31:0]  rsp_prim,
    output wire [31:0]  rsp_nodes,
    output wire [31:0]  rsp_leaves,
    output wire [31:0]  rsp_sat,
    output wire [31:0]  rsp_sat_edge,
    output wire [31:0]  rsp_restarts,
    output wire [31:0]  rsp_fetches,
    output wire         rsp_overflow,

    // memory: 64 B lines, one request outstanding
    output wire         mem_req_valid,
    input  wire         mem_req_ready,
    output wire [57:0]  mem_req_line,   // byte address >> 6
    input  wire         mem_rsp_valid,
    input  wire [511:0] mem_rsp_data
);
    localparam TAG_WIDTH = 1 + 8;        // {is_leaf, child / record index}
    localparam SP_BITS   = `CLOG2(STACK_SIZE + 1);
    localparam SI_BITS   = `LOG2UP(STACK_SIZE);

    localparam [7:0] KIND_INTERNAL  = 8'd0;
    localparam [7:0] KIND_LEAF_PROC = 8'd3;

    typedef enum logic [3:0] {
        S_IDLE,
        S_READ,     // window lines present? else fetch
        S_MEMW,     // wait for the line
        S_OBB,
        S_HDR,
        S_POP,
        S_KIND,
        S_NODE,     // issue child box tests
        S_WAIT_N,
        S_PUSH,
        S_LHDR,
        S_REC,      // next leaf record
        S_ISSUE_L,
        S_WAIT_L,
        S_FINISH,
        S_RSP
    } state_t;

    state_t state_r, ret_r;

    // ── byte-window reader over a two-line buffer ─────────────────────
    reg [63:0]       rd_addr_r;
    reg [6:0]        rd_len_r;           // 1..64
    reg [1:0]        bv_r;
    reg [1:0][57:0]  btag_r;
    reg [1:0][511:0] bdata_r;
    reg              fill_slot_r;
    reg [57:0]       fill_line_r;

    wire [57:0] line_a = rd_addr_r[63:6];
    wire [57:0] line_b = 58'((rd_addr_r + 64'(rd_len_r) - 64'd1) >> 6);

    wire a0 = bv_r[0] && (btag_r[0] == line_a);
    wire a1 = bv_r[1] && (btag_r[1] == line_a);
    wire b0 = bv_r[0] && (btag_r[0] == line_b);
    wire b1 = bv_r[1] && (btag_r[1] == line_b);
    wire have_a = a0 || a1;
    wire have_b = b0 || b1;

    // fetch the first missing line into the slot not holding the other one
    wire [57:0] fetch_line = have_a ? line_b : line_a;
    wire        keep_valid = have_a || (have_b && (line_b != line_a));
    wire        keep_slot  = have_a ? a1 : b1;
    wire        fetch_slot = keep_valid ? !keep_slot : 1'b0;

    wire [511:0]  lo   = a1 ? bdata_r[1] : bdata_r[0];
    wire [511:0]  hi   = b1 ? bdata_r[1] : bdata_r[0];
    wire [1023:0] pair = {hi, lo};
    wire [511:0]  win  = 512'(pair >> {rd_addr_r[5:0], 3'b000});

    `UNUSED_VAR (b0)

    // window fields (little-endian bytes)
    function automatic logic [31:0] w32(input logic [511:0] w, input integer byte_off);
        w32 = w[8*byte_off +: 32];
    endfunction

    // ── per-query state ───────────────────────────────────────────────
    reg [63:0]            scene_r;
    reg [2:0][31:0]       obb_c_r, obb_h_r;
    reg [2:0][2:0][31:0]  obb_R_r;

    reg [30:0]            stack_r [STACK_SIZE];
    reg [SP_BITS-1:0]     sp_r;
    reg [30:0]            cur_off_r;
    reg [7:0]             count_r;
    reg [1:0]             ci_r;           // child issue / push index
    reg [3:0]             hitmask_r;
    reg [7:0]             ri_r;           // next leaf record
    reg [31:0]            prim_base_r;
    reg [7:0]             inflight_r;

    reg                   hit_r;
    reg [31:0]            hit_prim_r;
    reg [31:0]            nodes_r, leaves_r, sat_r, edge_r, restarts_r, fetches_r;
    reg                   overflow_r;

    // ── datapath ──────────────────────────────────────────────────────
    wire                     setup_start = (state_r == S_OBB);
    wire                     setup_done;
    wire [2:0][31:0]         E, G;
    wire [2:0][2:0][31:0]    H;

    VX_rtu_obb_setup #(
        .LATENCY (LATENCY)
    ) setup (
        .clk   (clk),
        .reset (reset),
        .start (setup_start),
        .h     (obb_h_r),
        .R     (obb_R_r),
        .done  (setup_done),
        .E     (E),
        .G     (G),
        .H     (H)
    );

    // node child i of the windowed node
    wire [7:0]  node_n = (count_r > 8'd4) ? 8'd4 : count_r;
    wire [31:0] child_word = w32(win, 20 + 4 * int'(ci_r));
    wire        child_ok   = (8'(ci_r) < node_n) && (child_word != 32'd0);

    wire issue_n = (state_r == S_NODE) && setup_done && child_ok;
    wire issue_l = (state_r == S_ISSUE_L) && setup_done;
    wire issue   = issue_n || issue_l;

    wire [2:0][31:0] node_origin, rec_c, rec_h;
    wire [2:0][7:0]  node_exp, node_qmin, node_qmax;
    for (genvar a = 0; a < 3; ++a) begin : g_fields
        assign node_origin[a] = w32(win, 4 + 4 * a);
        assign node_exp[a]    = win[8 * (16 + a) +: 8];
        assign node_qmin[a]   = win[8 * (36 + 3 * int'(ci_r) + a) +: 8];
        assign node_qmax[a]   = win[8 * (48 + 3 * int'(ci_r) + a) +: 8];
        assign rec_c[a]       = w32(win, 4 * a);
        assign rec_h[a]       = w32(win, 12 + 4 * a);
    end

    wire                 box_valid;
    wire [TAG_WIDTH-1:0] box_tag;
    wire [2:0][31:0]     box_c, box_h;

    VX_rtu_obb_box #(
        .LATENCY   (LATENCY),
        .TAG_WIDTH (TAG_WIDTH)
    ) box (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (issue),
        .tag_in    (issue_l ? {1'b1, ri_r} : {1'b0, 6'd0, ci_r}),
        .raw       (issue_l),
        .origin    (node_origin),
        .exp       (node_exp),
        .qmin      (node_qmin),
        .qmax      (node_qmax),
        .rec_c     (rec_c),
        .rec_h     (rec_h),
        .valid_out (box_valid),
        .tag_out   (box_tag),
        .box_c     (box_c),
        .box_h     (box_h)
    );

    wire                 sat_valid;
    wire [TAG_WIDTH-1:0] sat_tag;
    wire                 face_sep, edge_sep;

    VX_rtu_obb_sat_pe #(
        .LATENCY   (LATENCY),
        .TAG_WIDTH (TAG_WIDTH)
    ) sat (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (box_valid),
        .tag_in    (box_tag),
        .box_c     (box_c),
        .box_h     (box_h),
        .obb_c     (obb_c_r),
        .R         (obb_R_r),
        .E         (E),
        .G         (G),
        .H         (H),
        .valid_out (sat_valid),
        .tag_out   (sat_tag),
        .face_sep  (face_sep),
        .edge_sep  (edge_sep)
    );

    wire sat_leaf    = sat_tag[8];
    wire sat_overlap = !face_sep && !edge_sep;
    // a leaf verdict after the first hit belongs to a test SimX never ran
    wire sat_count   = sat_valid && (!sat_leaf || !hit_r);

    // ── control ───────────────────────────────────────────────────────
    wire [SP_BITS-1:0] sp_top = sp_r - SP_BITS'(1);

    always_ff @(posedge clk) begin
        if (reset) begin
            state_r    <= S_IDLE;
            bv_r       <= '0;
            inflight_r <= '0;
        end else begin
            // verdicts arrive in issue order
            inflight_r <= inflight_r + 8'(issue) - 8'(sat_valid);
            if (sat_count) begin
                sat_r <= sat_r + 32'd1;
                if (!face_sep) begin
                    edge_r <= edge_r + 32'd1;
                end
                if (sat_overlap) begin
                    if (sat_leaf) begin
                        hit_r      <= 1'b1;
                        hit_prim_r <= prim_base_r + 32'(sat_tag[7:0]);
                    end else begin
                        hitmask_r[sat_tag[1:0]] <= 1'b1;
                    end
                end
            end

            case (state_r)
            S_IDLE: begin
                if (req_valid) begin
                    scene_r    <= req_scene;
                    sp_r       <= '0;
                    hit_r      <= 1'b0;
                    hit_prim_r <= '0;
                    nodes_r    <= '0;
                    leaves_r   <= '0;
                    sat_r      <= '0;
                    edge_r     <= '0;
                    restarts_r <= '0;
                    fetches_r  <= '0;
                    overflow_r <= 1'b0;
                    bv_r       <= '0;
                    rd_addr_r  <= req_obb;
                    rd_len_r   <= 7'd60;
                    ret_r      <= S_OBB;
                    state_r    <= S_READ;
                end
            end
            S_READ: begin
                if (have_a && have_b) begin
                    state_r <= ret_r;
                end else if (mem_req_ready) begin
                    fill_slot_r <= fetch_slot;
                    fill_line_r <= fetch_line;
                    state_r     <= S_MEMW;
                end
            end
            S_MEMW: begin
                if (mem_rsp_valid) begin
                    bdata_r[fill_slot_r] <= mem_rsp_data;
                    btag_r[fill_slot_r]  <= fill_line_r;
                    bv_r[fill_slot_r]    <= 1'b1;
                    fetches_r            <= fetches_r + 32'd1;
                    state_r              <= S_READ;
                end
            end
            S_OBB: begin
                // obb_t: center[3], half_extent[3], axis[3][3]
                for (integer a = 0; a < 3; ++a) begin
                    obb_c_r[a] <= w32(win, 4 * a);
                    obb_h_r[a] <= w32(win, 12 + 4 * a);
                    for (integer c = 0; c < 3; ++c) begin
                        obb_R_r[a][c] <= w32(win, 24 + 12 * a + 4 * c);
                    end
                end
                rd_addr_r <= scene_r;
                rd_len_r  <= 7'd4;
                ret_r     <= S_HDR;
                state_r   <= S_READ;
            end
            S_HDR: begin
                stack_r[0] <= win[30:0];
                sp_r       <= SP_BITS'(1);
                state_r    <= S_POP;
            end
            S_POP: begin
                if (sp_r == '0) begin
                    state_r <= S_FINISH;
                end else begin
                    sp_r      <= sp_top;
                    cur_off_r <= stack_r[SI_BITS'(sp_top)];
                    rd_addr_r <= scene_r + 64'(stack_r[SI_BITS'(sp_top)]);
                    rd_len_r  <= 7'd4;
                    ret_r     <= S_KIND;
                    state_r   <= S_READ;
                end
            end
            S_KIND: begin
                count_r <= win[15:8];
                if (win[7:0] == KIND_INTERNAL) begin
                    nodes_r   <= nodes_r + 32'd1;
                    ci_r      <= '0;
                    hitmask_r <= '0;
                    rd_len_r  <= 7'd64;
                    ret_r     <= S_NODE;
                    state_r   <= S_READ;
                end else if (win[7:0] == KIND_LEAF_PROC) begin
                    leaves_r <= leaves_r + 32'd1;
                    rd_len_r <= 7'd16;
                    ret_r    <= S_LHDR;
                    state_r  <= S_READ;
                end else begin
                    state_r <= S_POP;
                end
            end
            S_NODE: begin
                if (setup_done) begin
                    ci_r <= ci_r + 2'd1;
                    if (ci_r == 2'd3) begin
                        state_r <= S_WAIT_N;
                    end
                end
            end
            S_WAIT_N: begin
                if (inflight_r == '0) begin
                    ci_r    <= 2'd3;
                    state_r <= S_PUSH;
                end
            end
            S_PUSH: begin
                // children n-1 .. 0, so child 0 ends on top
                if (hitmask_r[ci_r]) begin
                    if (sp_r >= SP_BITS'(RESTART_DEPTH)) begin
                        restarts_r <= restarts_r + 32'd1;
                    end
                    if (sp_r == SP_BITS'(STACK_SIZE)) begin
                        overflow_r <= 1'b1;
                    end else begin
                        stack_r[SI_BITS'(sp_r)] <= child_word[30:0];
                        sp_r          <= sp_r + SP_BITS'(1);
                    end
                end
                ci_r <= ci_r - 2'd1;
                if (ci_r == 2'd0) begin
                    state_r <= S_POP;
                end
            end
            S_LHDR: begin
                prim_base_r <= w32(win, 12);
                ri_r        <= '0;
                state_r     <= S_REC;
            end
            S_REC: begin
                if (hit_r || (ri_r == count_r)) begin
                    state_r <= S_WAIT_L;
                end else begin
                    rd_addr_r <= scene_r + 64'(cur_off_r) + 64'd16 + 64'(ri_r) * 64'd24;
                    rd_len_r  <= 7'd24;
                    ret_r     <= S_ISSUE_L;
                    state_r   <= S_READ;
                end
            end
            S_ISSUE_L: begin
                if (setup_done) begin
                    ri_r    <= ri_r + 8'd1;
                    state_r <= S_REC;
                end
            end
            S_WAIT_L: begin
                if (inflight_r == '0) begin
                    state_r <= hit_r ? S_FINISH : S_POP;
                end
            end
            S_FINISH: begin
                // the setup engine must drain before the next query restarts it
                if (setup_done) begin
                    state_r <= S_RSP;
                end
            end
            S_RSP: begin
                if (rsp_ready) begin
                    state_r <= S_IDLE;
                end
            end
            default: state_r <= S_IDLE;
            endcase
        end
    end

    assign req_ready     = (state_r == S_IDLE);
    assign mem_req_valid = (state_r == S_READ) && !(have_a && have_b);
    assign mem_req_line  = fetch_line;

    assign rsp_valid     = (state_r == S_RSP);
    assign rsp_hit       = hit_r;
    assign rsp_prim      = hit_prim_r;
    assign rsp_nodes     = nodes_r;
    assign rsp_leaves    = leaves_r;
    assign rsp_sat       = sat_r;
    assign rsp_sat_edge  = edge_r;
    assign rsp_restarts  = restarts_r;
    assign rsp_fetches   = fetches_r;
    assign rsp_overflow  = overflow_r;

endmodule
