// VX_rtu_obb_walker against SimX's OBBWalker (sim/simx/rtu/rtu_walker.cpp), the
// RTU model rt_mod's OBB query (VX_RT_FLAG_OBB_QUERY) runs on.
//
// The scene is built exactly as tests/robotics/rt_mod/main.cpp builds it (chunked
// 4-ary CW-BVH4, LEAF_SIZE exact obstacle AABBs per procedural leaf) and both
// walkers read one memory image. Every query is checked against SimX for
//   hit, prim (on a hit), bvh_nodes_fetched, bvh_leaves_fetched,
//   bvh_sat_tests, bvh_sat_edge, bvh_stack_restarts
// and its hit against a brute-force obb_vs_aabb over every obstacle (the CPU
// check rt_mod verifies against).
//
// usage: rtu_obb_walker <data.bin> [--all] [--random N] [--latency L] [--seed S]
//   default     the queries rt_mod's kernel issues: per motion, poses in order,
//               links in order, stopping at the motion's first collision. Totals
//               compare with the [rtu-stats] of the SimX run of rt_mod.
//   --all       every link OBB in the file
//   --random N  then N random OBBs (half uniform over the scene, half placed
//               against an obstacle, so verdicts sit near the SAT boundary)
//   --latency L memory line latency in cycles (default 20)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "VVX_rtu_obb_walker.h"
#include "verilated.h"

#include <VX_types.h>
#include <rtu_cfg.h>
#include "rtu_types.h"
#include "rtu_walker.h"
#include "box_test.h"

using namespace vortex::rtu;

namespace {

// ── rt_mod scene layout (tests/robotics/rt_mod/common.h) ──────────────
constexpr float    kQuantPad = 1e-4f;   // RT_QUANT_PAD
constexpr uint32_t kLeafSize = 4;       // LEAF_SIZE

struct SceneHeader { uint32_t root_offset, kind, bytes, leaf_count; };
struct LeafHeader  { uint32_t kind_count, geometry_index, flags, prim_base; };
struct ProcBox     { float min[3], max[3]; };
struct Bvh4Node {
  uint32_t kind;
  float    origin[3];
  int8_t   exp[3];
  uint8_t  pad0;
  uint32_t child_offsets[4];
  uint8_t  qmin[4][3];
  uint8_t  qmax[4][3];
  uint8_t  pad1[4];
};
static_assert(sizeof(SceneHeader) == 16, "scene header layout");
static_assert(sizeof(LeafHeader) == 16, "leaf header layout");
static_assert(sizeof(Bvh4Node) == 64, "bvh4 node layout");

constexpr uint64_t kSceneBase = 0x10000000ull;
constexpr uint64_t kObbBase   = 0x40000000ull;   // rt_obb_t array, 64 B stride
constexpr uint32_t kObbStride = 64;

file_header_t         header;
std::vector<obb_t>    obbs;
std::vector<aabb_t>   obstacles;
std::vector<motion_t> motions;

std::vector<uint8_t>  scene;
std::vector<ProcBox>  boxes;
uint32_t              leaf_count = 0;

// keyed by line-aligned byte address, as SimX's SceneView expects
std::unordered_map<uint64_t, LineBuf> lines;

void load_file(const char* path) {
  FILE* f = std::fopen(path, "rb");
  bool ok;
  std::vector<uint8_t> labels;
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  ok = std::fread(&header, sizeof(header), 1, f) == 1;
  if (!ok || header.obb_size != sizeof(obb_t) || header.aabb_size != sizeof(aabb_t)) {
    std::fprintf(stderr, "bad data file %s\n", path);
    std::exit(1);
  }
  obbs.resize(size_t(header.num_poses) * header.links_per_pose);
  obstacles.resize(header.num_obstacles);
  motions.resize(header.num_motions);
  ok = std::fread(obbs.data(), sizeof(obb_t), obbs.size(), f) == obbs.size()
    && std::fread(obstacles.data(), sizeof(aabb_t), obstacles.size(), f) == obstacles.size()
    && std::fread(motions.data(), sizeof(motion_t), motions.size(), f) == motions.size();
  std::fclose(f);
  if (!ok) {
    std::fprintf(stderr, "short data file %s\n", path);
    std::exit(1);
  }
}

// ── scene builder: a copy of rt_mod/main.cpp's ───────────────────────
ProcBox merge(const ProcBox& a, const ProcBox& b) {
  ProcBox out;
  for (uint32_t dim = 0; dim < 3; dim++) {
    out.min[dim] = std::min(a.min[dim], b.min[dim]);
    out.max[dim] = std::max(a.max[dim], b.max[dim]);
  }
  return out;
}

void quantize(Bvh4Node* node, const ProcBox& bounds, const ProcBox* child_bounds, uint32_t n) {
  float origin_f;
  double origin, extent, step, quant_low, quant_high;
  int exp;
  for (uint32_t dim = 0; dim < 3; dim++) {
    origin_f = bounds.min[dim] - kQuantPad;
    origin = origin_f;
    extent = ((double) bounds.max[dim] + kQuantPad) - origin;
    exp = (int) std::ceil(std::log2(extent / 253.0));
    step = std::ldexp(1.0, exp);
    node->origin[dim] = origin_f;
    node->exp[dim] = (int8_t) exp;
    for (uint32_t child = 0; child < n; child++) {
      quant_low  = std::floor(((double) child_bounds[child].min[dim] - kQuantPad - origin) / step);
      quant_high = std::ceil (((double) child_bounds[child].max[dim] + kQuantPad - origin) / step);
      node->qmin[child][dim] = (uint8_t) std::min(std::max(quant_low, 0.0), 255.0);
      node->qmax[child][dim] = (uint8_t) std::min(std::max(quant_high, 0.0), 255.0);
    }
  }
}

uint32_t build_node(uint32_t first, uint32_t count, ProcBox& bounds) {
  const ProcBox empty = {{ INFINITY,  INFINITY,  INFINITY}, {-INFINITY, -INFINITY, -INFINITY}};
  uint32_t offset = uint32_t(scene.size());
  uint32_t chunk, n = 0;
  uint32_t words[4] = {0, 0, 0, 0};
  ProcBox child_bounds[4];
  LeafHeader* leaf_header;
  aabb_t* obstacle_data;
  Bvh4Node* node;
  bounds = empty;

  if (count <= kLeafSize) {
    scene.resize(offset + sizeof(LeafHeader) + sizeof(aabb_t) * count);
    leaf_header = reinterpret_cast<LeafHeader*>(scene.data() + offset);
    obstacle_data = reinterpret_cast<aabb_t*>(scene.data() + offset + sizeof(LeafHeader));
    leaf_header->kind_count = RTU_BVH_KIND_LEAF_PROC | (count << RTU_BVH_COUNT_SHIFT);
    leaf_header->prim_base = first;
    for (uint32_t i = 0; i < count; i++) {
      obstacle_data[i] = obstacles[first + i];
      bounds = merge(bounds, boxes[first + i]);
    }
    leaf_count++;
    return offset | RTU_BVH_CHILD_LEAF_FLAG;
  }

  scene.resize(offset + sizeof(Bvh4Node));
  chunk = (count + 3) / 4;
  for (uint32_t start = 0; start < count; start += chunk) {
    words[n] = build_node(first + start, std::min(chunk, count - start), child_bounds[n]);
    bounds = merge(bounds, child_bounds[n]);
    n++;
  }
  node = reinterpret_cast<Bvh4Node*>(scene.data() + offset);
  node->kind = RTU_BVH_KIND_INTERNAL | (n << RTU_BVH_COUNT_SHIFT);
  for (uint32_t child = 0; child < n; child++) {
    node->child_offsets[child] = words[child];
  }
  quantize(node, bounds, child_bounds, n);
  return offset;
}

void build_scene() {
  uint32_t root;
  ProcBox root_bounds;
  SceneHeader* scene_header;
  scene.assign(sizeof(SceneHeader), 0);
  boxes.resize(header.num_obstacles);
  for (uint32_t i = 0; i < header.num_obstacles; i++) {
    for (uint32_t dim = 0; dim < 3; dim++) {
      boxes[i].min[dim] = obstacles[i].center[dim] - obstacles[i].half_extent[dim];
      boxes[i].max[dim] = obstacles[i].center[dim] + obstacles[i].half_extent[dim];
    }
  }
  leaf_count = 0;
  root = build_node(0, header.num_obstacles, root_bounds);
  scene_header = reinterpret_cast<SceneHeader*>(scene.data());
  scene_header->root_offset = root & RTU_BVH_CHILD_OFFSET_MASK;
  scene_header->kind = RTU_SCENE_KIND_BVH4;
  scene_header->bytes = uint32_t(scene.size());
  scene_header->leaf_count = leaf_count;
}

// ── shared memory image ───────────────────────────────────────────────
void store(uint64_t addr, const void* src, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(src);
  for (size_t i = 0; i < n; ++i) {
    lines[(addr + i) & ~uint64_t(63)][(addr + i) & 63] = p[i];
  }
}

void store_obb(uint32_t index, const obb_t& o) {
  uint8_t rec[kObbStride] = {};
  std::memcpy(rec, &o, sizeof(obb_t));
  store(kObbBase + uint64_t(index) * kObbStride, rec, sizeof(rec));
}

// ── one query's outcome ───────────────────────────────────────────────
struct Outcome {
  bool     hit = false;
  uint32_t prim = 0;
  uint64_t nodes = 0, leaves = 0, sat = 0, edge = 0, restarts = 0;
  uint64_t fetches = 0, cycles = 0;
  bool     overflow = false;
};

Outcome simx_walk(uint32_t index) {
  SceneView sv;
  RtuReq req;
  LaneState l;
  PerfStats perf;
  OBBWalker walker;
  WalkResult r;
  Outcome o;
  sv.lines = &lines;
  sv.base_line = kSceneBase & ~uint64_t(63);
  sv.byte_off = uint32_t(kSceneBase & 63);
  // what check_obb_rt in rt_mod/kernel.cpp traces
  req.flags[0] = VX_RT_FLAG_OBB_QUERY;
  req.cull_mask[0] = 0xff;
  req.dir_x[0] = 1.f;
  req.tmin[0] = float(index);
  req.tmax[0] = 0.f;
  req.payload = kObbBase;
  r = walker.walk_lane(req, 0, sv, l, perf);
  if (r.stalled) {
    std::fprintf(stderr, "SimX walker read an unmapped line %llx\n", (unsigned long long)sv.miss_line);
    std::exit(1);
  }
  o.hit = l.hit;
  o.prim = l.hit ? l.hit_prim : 0;
  o.nodes = perf.bvh_nodes_fetched;
  o.leaves = perf.bvh_leaves_fetched;
  o.sat = perf.bvh_sat_tests;
  o.edge = perf.bvh_sat_edge;
  o.restarts = perf.bvh_stack_restarts;
  return o;
}

// ── the RTL walker and its memory ─────────────────────────────────────
class Rtl {
public:
  explicit Rtl(uint32_t latency) : latency_(latency) {
    top_.clk = 0;
    top_.reset = 1;
    top_.req_valid = 0;
    top_.rsp_ready = 0;
    top_.mem_req_ready = 0;
    top_.mem_rsp_valid = 0;
    for (int i = 0; i < 8; ++i) {
      step();
    }
    top_.reset = 0;
  }

  ~Rtl() { top_.final(); }

  Outcome walk(uint32_t index) {
    const uint64_t start = cycle_;
    const uint64_t limit = 10000000;
    bool accept;
    Outcome o;
    top_.req_valid = 1;
    top_.req_scene = kSceneBase;
    top_.req_obb = kObbBase + uint64_t(uint32_t(float(index))) * kObbStride;
    do {
      accept = top_.req_ready;
      step();
    } while (!accept);
    top_.req_valid = 0;
    while (!top_.rsp_valid) {
      step();
      if (cycle_ - start > limit) {
        std::fprintf(stderr, "RTL walker hung on query %u\n", index);
        std::exit(1);
      }
    }
    o.cycles = cycle_ - start;
    o.hit = top_.rsp_hit;
    o.prim = top_.rsp_hit ? top_.rsp_prim : 0;
    o.nodes = top_.rsp_nodes;
    o.leaves = top_.rsp_leaves;
    o.sat = top_.rsp_sat;
    o.edge = top_.rsp_sat_edge;
    o.restarts = top_.rsp_restarts;
    o.fetches = top_.rsp_fetches;
    o.overflow = top_.rsp_overflow;
    top_.rsp_ready = 1;
    step();
    top_.rsp_ready = 0;
    return o;
  }

  uint64_t unmapped() const { return unmapped_; }

private:
  void step() {
    bool req_fire, rsp_fire;
    uint64_t req_line;
    top_.mem_req_ready = !mem_busy_;
    top_.mem_rsp_valid = mem_busy_ && cycle_ >= mem_due_;
    if (top_.mem_rsp_valid) {
      fill_rsp();
    }
    top_.clk = 0;
    top_.eval();
    req_fire = top_.mem_req_valid && top_.mem_req_ready;
    rsp_fire = top_.mem_rsp_valid;
    req_line = top_.mem_req_line;
    top_.clk = 1;
    top_.eval();
    ++cycle_;
    if (rsp_fire) {
      mem_busy_ = false;
    }
    if (req_fire) {
      mem_busy_ = true;
      mem_line_ = req_line;
      mem_due_ = cycle_ + latency_ - 1;
    }
  }

  void fill_rsp() {
    auto it = lines.find(mem_line_ << 6);
    uint32_t w;
    if (it == lines.end()) {
      ++unmapped_;
    }
    for (int i = 0; i < 16; ++i) {
      w = 0;
      if (it != lines.end()) {
        std::memcpy(&w, it->second.data() + 4 * i, 4);
      }
      top_.mem_rsp_data[i] = w;
    }
  }

  VVX_rtu_obb_walker top_;
  uint32_t latency_;
  uint64_t cycle_ = 0;
  bool     mem_busy_ = false;
  uint64_t mem_line_ = 0;
  uint64_t mem_due_ = 0;
  uint64_t unmapped_ = 0;
};

// ── checking ──────────────────────────────────────────────────────────
struct Totals {
  uint64_t queries = 0, hits = 0;
  uint64_t nodes = 0, leaves = 0, sat = 0, edge = 0, restarts = 0;
  uint64_t fetches = 0, cycles = 0, max_cycles = 0;
  uint64_t simx_mismatch = 0, brute_mismatch = 0, overflow = 0;
};

bool brute_force(const obb_t& o) {
  for (const aabb_t& a : obstacles) {
    if (obb_vs_aabb(o, a)) {
      return true;
    }
  }
  return false;
}

bool check(Rtl& rtl, uint32_t index, const obb_t& obb, Totals& t) {
  const Outcome ref = simx_walk(index);
  const Outcome got = rtl.walk(index);
  const bool truth = brute_force(obb);
  const bool same = got.hit == ref.hit && got.prim == ref.prim && got.nodes == ref.nodes
                 && got.leaves == ref.leaves && got.sat == ref.sat && got.edge == ref.edge
                 && got.restarts == ref.restarts;
  const bool prim_ok = !got.hit || (got.prim < obstacles.size() && obb_vs_aabb(obb, obstacles[got.prim]));
  t.queries++;
  t.hits += got.hit;
  t.nodes += got.nodes;
  t.leaves += got.leaves;
  t.sat += got.sat;
  t.edge += got.edge;
  t.restarts += got.restarts;
  t.fetches += got.fetches;
  t.cycles += got.cycles;
  t.max_cycles = std::max(t.max_cycles, got.cycles);
  t.overflow += got.overflow;
  if (!same) {
    if (t.simx_mismatch < 10) {
      std::printf("MISMATCH vs SimX, query %u: rtl hit=%d prim=%u n=%llu l=%llu sat=%llu edge=%llu rst=%llu"
                  " | simx hit=%d prim=%u n=%llu l=%llu sat=%llu edge=%llu rst=%llu\n",
                  index, got.hit, got.prim, (unsigned long long)got.nodes, (unsigned long long)got.leaves,
                  (unsigned long long)got.sat, (unsigned long long)got.edge, (unsigned long long)got.restarts,
                  ref.hit, ref.prim, (unsigned long long)ref.nodes, (unsigned long long)ref.leaves,
                  (unsigned long long)ref.sat, (unsigned long long)ref.edge, (unsigned long long)ref.restarts);
    }
    t.simx_mismatch++;
  }
  if (got.hit != truth || !prim_ok) {
    if (t.brute_mismatch < 10) {
      std::printf("MISMATCH vs brute force, query %u: rtl hit=%d prim=%u, brute force hit=%d\n",
                  index, got.hit, got.prim, truth);
    }
    t.brute_mismatch++;
  }
  return got.hit;
}

void report(const char* name, const Totals& t) {
  std::printf("[%s] queries=%llu hits=%llu\n", name,
              (unsigned long long)t.queries, (unsigned long long)t.hits);
  std::printf("[%s] bvh_nodes=%llu bvh_leaves=%llu sat_tests=%llu sat_edge=%llu stack_restarts=%llu\n", name,
              (unsigned long long)t.nodes, (unsigned long long)t.leaves, (unsigned long long)t.sat,
              (unsigned long long)t.edge, (unsigned long long)t.restarts);
  std::printf("[%s] line_fetches=%llu cycles=%llu avg_cycles=%.1f max_cycles=%llu\n", name,
              (unsigned long long)t.fetches, (unsigned long long)t.cycles,
              t.queries ? double(t.cycles) / double(t.queries) : 0.0, (unsigned long long)t.max_cycles);
  std::printf("[%s] mismatches: vs SimX=%llu vs brute force=%llu stack overflows=%llu\n", name,
              (unsigned long long)t.simx_mismatch, (unsigned long long)t.brute_mismatch,
              (unsigned long long)t.overflow);
}

obb_t random_obb(std::mt19937& rng, bool near_obstacle, const ProcBox& world) {
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  std::uniform_real_distribution<float> sym(-1.f, 1.f);
  std::normal_distribution<float> gauss(0.f, 1.f);
  const obb_t& like = obbs[rng() % obbs.size()];
  const aabb_t& near = obstacles[rng() % obstacles.size()];
  float q[4], len = 0.f, s, reach;
  obb_t o;
  for (int i = 0; i < 4; ++i) {
    q[i] = gauss(rng);
    len += q[i] * q[i];
  }
  len = std::sqrt(len);
  for (int i = 0; i < 4; ++i) {
    q[i] /= len;
  }
  // rows of the rotation matrix are the OBB axes
  o.axis[0][0] = 1 - 2 * (q[2] * q[2] + q[3] * q[3]);
  o.axis[0][1] = 2 * (q[1] * q[2] + q[0] * q[3]);
  o.axis[0][2] = 2 * (q[1] * q[3] - q[0] * q[2]);
  o.axis[1][0] = 2 * (q[1] * q[2] - q[0] * q[3]);
  o.axis[1][1] = 1 - 2 * (q[1] * q[1] + q[3] * q[3]);
  o.axis[1][2] = 2 * (q[2] * q[3] + q[0] * q[1]);
  o.axis[2][0] = 2 * (q[1] * q[3] + q[0] * q[2]);
  o.axis[2][1] = 2 * (q[2] * q[3] - q[0] * q[1]);
  o.axis[2][2] = 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
  s = 0.25f + 1.75f * u01(rng);
  for (int a = 0; a < 3; ++a) {
    o.half_extent[a] = like.half_extent[a] * s;
  }
  for (int a = 0; a < 3; ++a) {
    if (near_obstacle) {
      reach = near.half_extent[a] + o.half_extent[0] + o.half_extent[1] + o.half_extent[2];
      o.center[a] = near.center[a] + 0.8f * reach * sym(rng);
    } else {
      o.center[a] = world.min[a] + (world.max[a] - world.min[a]) * (1.2f * u01(rng) - 0.1f);
    }
  }
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path = nullptr;
  bool all = false;
  uint32_t random_n = 0, latency = 20, seed = 1;
  std::string arg;
  Totals cdq, every, rnd;
  ProcBox world = {{ INFINITY,  INFINITY,  INFINITY}, {-INFINITY, -INFINITY, -INFINITY}};
  uint32_t L, pose, index;
  bool collided;
  int status;

  Verilated::commandArgs(argc, argv);
  for (int i = 1; i < argc; ++i) {
    arg = argv[i];
    if (arg == "--all") {
      all = true;
    } else if (arg == "--random" && i + 1 < argc) {
      random_n = uint32_t(std::atoi(argv[++i]));
    } else if (arg == "--latency" && i + 1 < argc) {
      latency = uint32_t(std::max(1, std::atoi(argv[++i])));
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = uint32_t(std::atoi(argv[++i]));
    } else if (arg[0] != '-' && arg[0] != '+') {
      path = argv[i];
    }
  }
  if (!path) {
    std::fprintf(stderr, "usage: %s <data.bin> [--all] [--random N] [--latency L] [--seed S]\n", argv[0]);
    return 2;
  }

  load_file(path);
  build_scene();
  store(kSceneBase, scene.data(), scene.size());
  for (uint32_t i = 0; i < obbs.size(); ++i) {
    store_obb(i, obbs[i]);
  }
  std::printf("data=%s motions=%u poses=%u links=%u obstacles=%u scene=%zuB leaves=%u latency=%u\n",
              path, header.num_motions, header.num_poses, header.links_per_pose,
              header.num_obstacles, scene.size(), leaf_count, latency);

  Rtl rtl(latency);

  // the kernel's queries, in its order
  L = header.links_per_pose;
  for (uint32_t m = 0; m < header.num_motions; ++m) {
    collided = false;
    for (uint32_t p = 0; p < motions[m].num_poses && !collided; ++p) {
      pose = motions[m].first_pose + p;
      for (uint32_t k = 0; k < L && !collided; ++k) {
        index = pose * L + k;
        collided = check(rtl, index, obbs[index], cdq);
      }
    }
  }
  report("cdq", cdq);

  if (all) {
    for (uint32_t i = 0; i < obbs.size(); ++i) {
      check(rtl, i, obbs[i], every);
    }
    report("all", every);
  }

  if (random_n) {
    std::mt19937 rng(seed);
    obb_t o;
    for (const ProcBox& b : boxes) {
      world = merge(world, b);
    }
    for (uint32_t i = 0; i < random_n; ++i) {
      o = random_obb(rng, (i & 1) != 0, world);
      index = uint32_t(obbs.size()) + i;
      store_obb(index, o);
      check(rtl, index, o, rnd);
    }
    report("random", rnd);
  }

  status = (cdq.simx_mismatch || cdq.brute_mismatch || cdq.overflow
         || every.simx_mismatch || every.brute_mismatch || every.overflow
         || rnd.simx_mismatch || rnd.brute_mismatch || rnd.overflow
         || rtl.unmapped()) ? 1 : 0;
  std::printf("%s\n", status ? "FAILED" : "PASSED");
  return status;
}
