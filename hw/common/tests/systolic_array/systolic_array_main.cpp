#include "VTiledSystolicArray.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef ARRAY_TILE_M
#define ARRAY_TILE_M 4
#endif
#ifndef ARRAY_TILE_N
#define ARRAY_TILE_N 4
#endif
#ifndef ARRAY_GRID_M
#define ARRAY_GRID_M 2
#endif
#ifndef ARRAY_GRID_N
#define ARRAY_GRID_N 2
#endif
#ifndef ARRAY_MAX_K
#define ARRAY_MAX_K 32
#endif

static constexpr unsigned kLanes = ARRAY_GRID_M * ARRAY_GRID_N;
static constexpr unsigned kFullM = ARRAY_GRID_M * ARRAY_TILE_M;
static constexpr unsigned kFullN = ARRAY_GRID_N * ARRAY_TILE_N;

struct Shape {
  unsigned m;
  unsigned n;
  unsigned k;
};

using Matrix8 = std::vector<int8_t>;
using Matrix32 = std::vector<int32_t>;

#if VM_TRACE
static VerilatedVcdC *wave = nullptr;
static uint64_t sim_time = 0;
static void dump_wave() {
  if (wave)
    wave->dump(sim_time++);
}
static void close_wave() {
  if (wave) {
    wave->close();
    delete wave;
    wave = nullptr;
  }
}
#else
static void dump_wave() {}
static void close_wave() {}
#endif

static void tick(VTiledSystolicArray &top) {
  top.clk = 0;
  top.eval();
  dump_wave();
  top.clk = 1;
  top.eval();
  dump_wave();
}

static int fail(const char *message) {
  std::fprintf(stderr, "Tiled systolic-array regression: FAIL: %s\n", message);
  close_wave();
  return 1;
}

#define LANE_SETTER(name, type)                                                                    \
  static void set_##name(VTiledSystolicArray &top, unsigned lane, type value) {                    \
    switch (lane) {                                                                                \
    case 0:                                                                                        \
      top.name = value;                                                                            \
      break;                                                                                       \
    case 1:                                                                                        \
      top.tile1_##name = value;                                                                    \
      break;                                                                                       \
    case 2:                                                                                        \
      top.tile2_##name = value;                                                                    \
      break;                                                                                       \
    case 3:                                                                                        \
      top.tile3_##name = value;                                                                    \
      break;                                                                                       \
    case 4:                                                                                        \
      top.tile4_##name = value;                                                                    \
      break;                                                                                       \
    case 5:                                                                                        \
      top.tile5_##name = value;                                                                    \
      break;                                                                                       \
    case 6:                                                                                        \
      top.tile6_##name = value;                                                                    \
      break;                                                                                       \
    case 7:                                                                                        \
      top.tile7_##name = value;                                                                    \
      break;                                                                                       \
    case 8:                                                                                        \
      top.tile8_##name = value;                                                                    \
      break;                                                                                       \
    case 9:                                                                                        \
      top.tile9_##name = value;                                                                    \
      break;                                                                                       \
    case 10:                                                                                       \
      top.tile10_##name = value;                                                                   \
      break;                                                                                       \
    case 11:                                                                                       \
      top.tile11_##name = value;                                                                   \
      break;                                                                                       \
    case 12:                                                                                       \
      top.tile12_##name = value;                                                                   \
      break;                                                                                       \
    case 13:                                                                                       \
      top.tile13_##name = value;                                                                   \
      break;                                                                                       \
    case 14:                                                                                       \
      top.tile14_##name = value;                                                                   \
      break;                                                                                       \
    default:                                                                                       \
      top.tile15_##name = value;                                                                   \
      break;                                                                                       \
    }                                                                                              \
  }

#define LANE_GETTER(name, type)                                                                    \
  static type get_##name(const VTiledSystolicArray &top, unsigned lane) {                          \
    switch (lane) {                                                                                \
    case 0:                                                                                        \
      return top.name;                                                                             \
    case 1:                                                                                        \
      return top.tile1_##name;                                                                     \
    case 2:                                                                                        \
      return top.tile2_##name;                                                                     \
    case 3:                                                                                        \
      return top.tile3_##name;                                                                     \
    case 4:                                                                                        \
      return top.tile4_##name;                                                                     \
    case 5:                                                                                        \
      return top.tile5_##name;                                                                     \
    case 6:                                                                                        \
      return top.tile6_##name;                                                                     \
    case 7:                                                                                        \
      return top.tile7_##name;                                                                     \
    case 8:                                                                                        \
      return top.tile8_##name;                                                                     \
    case 9:                                                                                        \
      return top.tile9_##name;                                                                     \
    case 10:                                                                                       \
      return top.tile10_##name;                                                                    \
    case 11:                                                                                       \
      return top.tile11_##name;                                                                    \
    case 12:                                                                                       \
      return top.tile12_##name;                                                                    \
    case 13:                                                                                       \
      return top.tile13_##name;                                                                    \
    case 14:                                                                                       \
      return top.tile14_##name;                                                                    \
    default:                                                                                       \
      return top.tile15_##name;                                                                    \
    }                                                                                              \
  }

LANE_SETTER(cfg_valid, uint8_t)
LANE_SETTER(cfg_m, uint8_t)
LANE_SETTER(cfg_n, uint8_t)
LANE_SETTER(cfg_k, uint8_t)
LANE_GETTER(cfg_ready, uint8_t)
LANE_SETTER(a_valid, uint8_t)
LANE_SETTER(a_data, uint8_t)
LANE_GETTER(a_ready, uint8_t)
LANE_SETTER(b_valid, uint8_t)
LANE_SETTER(b_data, uint8_t)
LANE_GETTER(b_ready, uint8_t)
LANE_SETTER(start_valid, uint8_t)
LANE_GETTER(start_ready, uint8_t)
LANE_GETTER(c_valid, uint8_t)
LANE_SETTER(c_ready, uint8_t)
LANE_GETTER(c_ready, uint8_t)
LANE_GETTER(c_data, uint32_t)

static void idle_inputs(VTiledSystolicArray &top) {
  top.cfg_join = 0;
  for (unsigned lane = 0; lane < kLanes; ++lane) {
    set_cfg_valid(top, lane, 0);
    set_a_valid(top, lane, 0);
    set_b_valid(top, lane, 0);
    set_start_valid(top, lane, 0);
    set_c_ready(top, lane, 0);
  }
}

static void reset(VTiledSystolicArray &top) {
  top.reset = 1;
  idle_inputs(top);
  tick(top);
  tick(top);
  top.reset = 0;
  tick(top);
}

static Matrix32 golden(const Shape &shape, const Matrix8 &a, const Matrix8 &b) {
  Matrix32 c(shape.m * shape.n, 0);
  for (unsigned row = 0; row < shape.m; ++row)
    for (unsigned col = 0; col < shape.n; ++col)
      for (unsigned depth = 0; depth < shape.k; ++depth)
        c[row * shape.n + col] += static_cast<int32_t>(a[row * shape.k + depth]) *
                                  static_cast<int32_t>(b[depth * shape.n + col]);
  return c;
}

static bool configure(VTiledSystolicArray &top, unsigned lane, const Shape &shape,
                      bool join = false) {
  top.cfg_join = lane == 0 && join;
  set_cfg_m(top, lane, shape.m);
  set_cfg_n(top, lane, shape.n);
  set_cfg_k(top, lane, shape.k);
  set_cfg_valid(top, lane, 1);
  top.eval();
  if (!get_cfg_ready(top, lane))
    return false;
  tick(top);
  set_cfg_valid(top, lane, 0);
  top.cfg_join = 0;
  return true;
}

static bool reject_config(VTiledSystolicArray &top, unsigned lane, const Shape &shape,
                          bool join = false) {
  top.cfg_join = lane == 0 && join;
  set_cfg_m(top, lane, shape.m);
  set_cfg_n(top, lane, shape.n);
  set_cfg_k(top, lane, shape.k);
  set_cfg_valid(top, lane, 1);
  top.eval();
  const bool rejected = !get_cfg_ready(top, lane);
  tick(top);
  set_cfg_valid(top, lane, 0);
  top.cfg_join = 0;
  return rejected;
}

static bool load_one(VTiledSystolicArray &top, unsigned lane, const Matrix8 &a, const Matrix8 &b,
                     bool hold_start = false) {
  unsigned a_index = 0;
  unsigned b_index = 0;
  unsigned cycle = 0;

  set_start_valid(top, lane, hold_start);
  top.eval();
  if (get_start_ready(top, lane))
    return false;

  while (a_index < a.size() || b_index < b.size()) {
    const bool drive_a = a_index < a.size() && cycle % 3 != 1;
    const bool drive_b = b_index < b.size() && cycle % 4 != 2;
    set_a_valid(top, lane, drive_a);
    set_b_valid(top, lane, drive_b);
    if (drive_a)
      set_a_data(top, lane, static_cast<uint8_t>(a[a_index]));
    if (drive_b)
      set_b_data(top, lane, static_cast<uint8_t>(b[b_index]));
    top.eval();
    const bool a_fire = drive_a && get_a_ready(top, lane);
    const bool b_fire = drive_b && get_b_ready(top, lane);
    tick(top);
    if (a_fire)
      ++a_index;
    if (b_fire)
      ++b_index;
    if (++cycle > 20000)
      return false;
  }

  set_a_valid(top, lane, 0);
  set_b_valid(top, lane, 0);
  top.eval();
  if (get_a_ready(top, lane) || get_b_ready(top, lane) || !get_start_ready(top, lane))
    return false;
  if (!hold_start)
    set_start_valid(top, lane, 1);
  top.eval();
  if (!get_start_ready(top, lane))
    return false;
  tick(top);
  set_start_valid(top, lane, 0);
  return true;
}

static bool collect_one(VTiledSystolicArray &top, unsigned lane, const Matrix32 &expected) {
  unsigned output_index = 0;
  bool holding = false;
  uint32_t held_data = 0;

  for (unsigned cycle = 0; cycle < 30000; ++cycle) {
    set_c_ready(top, lane, cycle % 5 != 0);
    top.eval();
    if (get_c_valid(top, lane) && !get_c_ready(top, lane)) {
      const uint32_t current = get_c_data(top, lane);
      if (holding && current != held_data)
        return false;
      holding = true;
      held_data = current;
    }
    const bool fire = get_c_valid(top, lane) && get_c_ready(top, lane);
    const int32_t value = static_cast<int32_t>(get_c_data(top, lane));
    if (fire) {
      if (output_index >= expected.size() || value != expected[output_index])
        return false;
      ++output_index;
      holding = false;
    }
    tick(top);
    if (output_index == expected.size()) {
      set_c_ready(top, lane, 0);
      return true;
    }
  }
  return false;
}

static bool run_one(VTiledSystolicArray &top, unsigned lane, const Shape &shape, const Matrix8 &a,
                    const Matrix8 &b, bool send_config, bool join = false,
                    bool hold_start = false) {
  if (send_config && !configure(top, lane, shape, join))
    return false;
  return load_one(top, lane, a, b, hold_start) && collect_one(top, lane, golden(shape, a, b));
}

static Matrix8 random_matrix(unsigned elements, uint32_t &state) {
  Matrix8 values(elements);
  for (auto &value : values) {
    state = state * 1664525U + 1013904223U;
    value = static_cast<int8_t>(state >> 24);
  }
  return values;
}

static Matrix8 identity_matrix(unsigned size) {
  Matrix8 values(size * size, 0);
  for (unsigned index = 0; index < size; ++index)
    values[index * size + index] = 1;
  return values;
}

struct LaneCase {
  Shape shape;
  Matrix8 a;
  Matrix8 b;
  Matrix32 expected;
  unsigned a_index = 0;
  unsigned b_index = 0;
  unsigned output_index = 0;
  bool holding = false;
  uint32_t held_data = 0;
};

static bool run_parallel_lanes(VTiledSystolicArray &top, std::array<LaneCase, kLanes> &cases,
                               bool send_config) {
  if (send_config) {
    for (unsigned lane = 0; lane < kLanes; ++lane)
      if (!configure(top, lane, cases[lane].shape, false))
        return false;
  }

  for (auto &test : cases) {
    test.a_index = 0;
    test.b_index = 0;
    test.output_index = 0;
    test.holding = false;
  }

  for (unsigned cycle = 0; cycle < 30000; ++cycle) {
    bool all_loaded = true;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      auto &test = cases[lane];
      const bool drive_a = test.a_index < test.a.size() && (cycle + lane) % 3 != 1;
      const bool drive_b = test.b_index < test.b.size() && (cycle + 2 * lane) % 4 != 2;
      set_a_valid(top, lane, drive_a);
      set_b_valid(top, lane, drive_b);
      if (drive_a)
        set_a_data(top, lane, static_cast<uint8_t>(test.a[test.a_index]));
      if (drive_b)
        set_b_data(top, lane, static_cast<uint8_t>(test.b[test.b_index]));
      all_loaded &= test.a_index == test.a.size() && test.b_index == test.b.size();
    }
    top.eval();
    std::array<bool, kLanes> a_fire{};
    std::array<bool, kLanes> b_fire{};
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      a_fire[lane] = get_a_ready(top, lane) && cases[lane].a_index < cases[lane].a.size() &&
                     (cycle + lane) % 3 != 1;
      b_fire[lane] = get_b_ready(top, lane) && cases[lane].b_index < cases[lane].b.size() &&
                     (cycle + 2 * lane) % 4 != 2;
    }
    tick(top);
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      if (a_fire[lane])
        ++cases[lane].a_index;
      if (b_fire[lane])
        ++cases[lane].b_index;
    }
    if (all_loaded)
      break;
    if (cycle == 29999)
      return false;
  }

  for (unsigned lane = 0; lane < kLanes; ++lane) {
    set_a_valid(top, lane, 0);
    set_b_valid(top, lane, 0);
  }

  // Deliberately start the lanes on different cycles.
  for (unsigned lane = 0; lane < kLanes; ++lane) {
    for (unsigned delay = 0; delay < lane; ++delay)
      tick(top);
    set_start_valid(top, lane, 1);
    top.eval();
    if (!get_start_ready(top, lane))
      return false;
    tick(top);
    set_start_valid(top, lane, 0);
  }

  for (unsigned cycle = 0; cycle < 30000; ++cycle) {
    bool complete = true;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      auto &test = cases[lane];
      const bool ready = (cycle + lane) % (lane + 3) != 0;
      set_c_ready(top, lane, ready);
    }
    top.eval();
    std::array<bool, kLanes> fire{};
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      auto &test = cases[lane];
      if (get_c_valid(top, lane) && !get_c_ready(top, lane)) {
        const uint32_t current = get_c_data(top, lane);
        if (test.holding && current != test.held_data)
          return false;
        test.holding = true;
        test.held_data = current;
      }
      fire[lane] = get_c_valid(top, lane) && get_c_ready(top, lane);
      if (fire[lane]) {
        if (test.output_index >= test.expected.size() ||
            static_cast<int32_t>(get_c_data(top, lane)) != test.expected[test.output_index])
          return false;
      }
    }
    tick(top);
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      if (fire[lane]) {
        ++cases[lane].output_index;
        cases[lane].holding = false;
      }
      complete &= cases[lane].output_index == cases[lane].expected.size();
    }
    if (complete) {
      for (unsigned lane = 0; lane < kLanes; ++lane)
        set_c_ready(top, lane, 0);
      return true;
    }
  }
  return false;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  VTiledSystolicArray top;

#if VM_TRACE
  if (argc > 2 && argv[2][0] != '\0') {
    Verilated::traceEverOn(true);
    wave = new VerilatedVcdC;
    top.trace(wave, 99);
    wave->open(argv[2]);
    std::printf("VCD waveform: %s\n", argv[2]);
  }
#endif

  reset(top);

  if (!reject_config(top, 0, {0, 1, 1}) || !reject_config(top, 0, {ARRAY_TILE_M + 1U, 1, 1}) ||
      !reject_config(top, 1, {1, ARRAY_TILE_N + 1U, 1}) ||
      !reject_config(top, 0, {kFullM + 1U, 1, 1}, true) ||
      !reject_config(top, 0, {1, kFullN + 1U, 1}, true) ||
      !reject_config(top, 0, {1, 1, ARRAY_MAX_K + 1U}, true))
    return fail("invalid configuration accepted");

  uint32_t random_state = 0x4f70656eU;
  std::array<LaneCase, kLanes> parallel;
  std::array<Shape, kLanes> small_shapes;
  for (unsigned lane = 0; lane < kLanes; ++lane) {
    small_shapes[lane] = {1U + lane % unsigned(ARRAY_TILE_M),
                          1U + (2U * lane) % unsigned(ARRAY_TILE_N),
                          1U + (3U * lane) % unsigned(ARRAY_MAX_K)};
  }
  for (unsigned lane = 0; lane < kLanes; ++lane) {
    parallel[lane].shape = small_shapes[lane];
    parallel[lane].a = random_matrix(small_shapes[lane].m * small_shapes[lane].k, random_state);
    parallel[lane].b = random_matrix(small_shapes[lane].k * small_shapes[lane].n, random_state);
    parallel[lane].expected = golden(small_shapes[lane], parallel[lane].a, parallel[lane].b);
  }
  parallel[0].a[0] = -128;
  parallel[0].b[0] = 127;
  parallel[0].expected = golden(parallel[0].shape, parallel[0].a, parallel[0].b);

  if (!run_parallel_lanes(top, parallel, true))
    return fail("parallel independent-lane case");

  // All active lane configurations persist across independent transactions.
  for (unsigned lane = 0; lane < kLanes; ++lane) {
    parallel[lane].a = random_matrix(parallel[lane].shape.m * parallel[lane].shape.k, random_state);
    parallel[lane].b = random_matrix(parallel[lane].shape.k * parallel[lane].shape.n, random_state);
    parallel[lane].expected = golden(parallel[lane].shape, parallel[lane].a, parallel[lane].b);
  }
  if (!run_parallel_lanes(top, parallel, false))
    return fail("retained parallel-lane configuration case");

  // A partial small-lane load prevents lane zero from reserving all tiles.
  if (kLanes > 1) {
    if (!configure(top, 1, small_shapes[1], false))
      return fail("join-conflict setup");
    set_a_valid(top, 1, 1);
    set_a_data(top, 1, 7);
    tick(top);
    set_a_valid(top, 1, 0);
    if (!reject_config(top, 0, {kFullM, kFullN, std::min(4U, unsigned(ARRAY_MAX_K))}, true))
      return fail("join accepted while another tile had partial data");
    reset(top);
  }

  std::vector<Shape> joined_shapes;
  auto add_joined = [&](unsigned m, unsigned n, unsigned k) {
    if (m && n && k && m <= kFullM && n <= kFullN && k <= ARRAY_MAX_K)
      joined_shapes.push_back({m, n, k});
  };
  add_joined(1, 1, 1);
  add_joined(std::min(3U, kFullM), std::min(7U, kFullN), std::min(3U, unsigned(ARRAY_MAX_K)));
  add_joined(std::min(4U, kFullM), kFullN, std::min(5U, unsigned(ARRAY_MAX_K)));
  add_joined(std::min(5U, kFullM), std::min(5U, kFullN), std::min(6U, unsigned(ARRAY_MAX_K)));
  add_joined(std::min(5U, kFullM), kFullN, std::min(7U, unsigned(ARRAY_MAX_K)));
  add_joined(kFullM, std::min(5U, kFullN), std::min(8U, unsigned(ARRAY_MAX_K)));
  add_joined(kFullM, kFullN, ARRAY_MAX_K);

  for (unsigned index = 0; index < joined_shapes.size(); ++index) {
    const Shape shape = joined_shapes[index];
    Matrix8 a = random_matrix(shape.m * shape.k, random_state);
    Matrix8 b = random_matrix(shape.k * shape.n, random_state);
    if (!run_one(top, 0, shape, a, b, true, true, index == 0))
      return fail("joined matrix case");
    top.eval();
    for (unsigned lane = 1; lane < kLanes; ++lane)
      if (get_cfg_ready(top, lane) || get_a_ready(top, lane) || get_b_ready(top, lane) ||
          get_start_ready(top, lane) || get_c_valid(top, lane))
        return fail("secondary lane active in joined mode");
  }

  const unsigned square = std::min(std::min(kFullM, kFullN), unsigned(ARRAY_MAX_K));
  const Shape square_shape{square, square, square};
  Matrix8 identity = identity_matrix(square);
  Matrix8 identity_rhs = random_matrix(square * square, random_state);
  if (!run_one(top, 0, square_shape, identity, identity_rhs, true, true))
    return fail("joined identity matrix case");
  Matrix8 zero(square * square, 0);
  if (!run_one(top, 0, square_shape, zero, identity_rhs, true, true))
    return fail("joined zero matrix case");

  // Exit joined mode through a lane-zero small configuration.
  if (!configure(top, 0, small_shapes[0], false))
    return fail("joined-mode exit");
  for (unsigned lane = 1; lane < kLanes; ++lane)
    if (!configure(top, lane, small_shapes[lane], false))
      return fail("secondary lane reconfiguration after joined mode");

  for (unsigned lane = 0; lane < kLanes; ++lane) {
    parallel[lane].shape = small_shapes[lane];
    parallel[lane].a = random_matrix(small_shapes[lane].m * small_shapes[lane].k, random_state);
    parallel[lane].b = random_matrix(small_shapes[lane].k * small_shapes[lane].n, random_state);
    parallel[lane].expected = golden(small_shapes[lane], parallel[lane].a, parallel[lane].b);
  }
  if (!run_parallel_lanes(top, parallel, false))
    return fail("independent operation after joined mode");

  // Reset recovery while a joined computation is in flight.
  const Shape recovery = joined_shapes.back();
  Matrix8 recovery_a = random_matrix(recovery.m * recovery.k, random_state);
  Matrix8 recovery_b = random_matrix(recovery.k * recovery.n, random_state);
  if (!configure(top, 0, recovery, true) || !load_one(top, 0, recovery_a, recovery_b))
    return fail("joined reset setup");
  for (unsigned cycle = 0; cycle < 4; ++cycle)
    tick(top);
  reset(top);
  if (!run_one(top, 0, recovery, recovery_a, recovery_b, true, true))
    return fail("joined reset recovery");

  // Reset while the first output is stalled, then replay the transaction.
  if (!configure(top, 0, recovery, true) || !load_one(top, 0, recovery_a, recovery_b))
    return fail("joined output-reset setup");
  set_c_ready(top, 0, 0);
  bool reached_output = false;
  for (unsigned cycle = 0; cycle < 30000; ++cycle) {
    top.eval();
    if (get_c_valid(top, 0)) {
      reached_output = true;
      break;
    }
    tick(top);
  }
  if (!reached_output)
    return fail("joined output-reset timeout");
  reset(top);
  if (!run_one(top, 0, recovery, recovery_a, recovery_b, true, true))
    return fail("joined output-reset recovery");

  top.final();
  close_wave();
  std::printf("Tiled systolic-array regression: PASS tile=%dx%d grid=%dx%d maxK=%d\n", ARRAY_TILE_M,
              ARRAY_TILE_N, ARRAY_GRID_M, ARRAY_GRID_N, ARRAY_MAX_K);
  return 0;
}
