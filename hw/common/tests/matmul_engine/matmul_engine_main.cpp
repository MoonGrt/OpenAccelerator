#include "VMatMulEngine.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifndef NETWORK_ARRAY_M
#define NETWORK_ARRAY_M 4
#endif
#ifndef NETWORK_ARRAY_N
#define NETWORK_ARRAY_N 4
#endif
#ifndef NETWORK_ARRAY_MAX_K
#define NETWORK_ARRAY_MAX_K 32
#endif
#ifndef NETWORK_WEIGHT_WIDTH
#define NETWORK_WEIGHT_WIDTH 8
#endif

namespace {

uint64_t simulationCycles = 0;

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "MatMulEngine: %s\n", message);
  std::exit(1);
}

void tick(VMatMulEngine &dut) {
  dut.clk = 0;
  dut.eval();
  dut.clk = 1;
  dut.eval();
  dut.clk = 0;
  dut.eval();
  ++simulationCycles;
}

std::vector<int32_t> golden(const std::vector<int8_t> &a, const std::vector<int8_t> &b, int m,
                            int n, int k) {
  std::vector<int32_t> result(m * n);
  for (int row = 0; row < m; ++row)
    for (int col = 0; col < n; ++col)
      for (int depth = 0; depth < k; ++depth)
        result[row * n + col] += static_cast<int32_t>(a[row * k + depth]) * b[depth * n + col];
  return result;
}

void configure(VMatMulEngine &dut, int m, int n, int k) {
  dut.cfg_m = m;
  dut.cfg_n = n;
  dut.cfg_k = k;
  dut.cfg_valid = 1;
  dut.eval();
  if (!dut.cfg_ready)
    fail("legal configuration was rejected");
  tick(dut);
  dut.cfg_valid = 0;
}

void runCase(VMatMulEngine &dut, int m, int n, int k, const std::vector<int8_t> &a,
             const std::vector<int8_t> &b) {
  configure(dut, m, n, k);
  size_t aIndex = 0;
  size_t bIndex = 0;
  while (aIndex < a.size() || bIndex < b.size()) {
    dut.a_valid = aIndex < a.size();
    dut.b_valid = bIndex < b.size();
    if (aIndex < a.size())
      dut.a_data = static_cast<uint8_t>(a[aIndex]);
    if (bIndex < b.size())
      dut.b_data = static_cast<uint8_t>(b[bIndex]);
    dut.eval();
    const bool takeA = dut.a_valid && dut.a_ready;
    const bool takeB = dut.b_valid && dut.b_ready;
    if (aIndex + 1 < a.size() || bIndex + 1 < b.size()) {
      if (dut.start_ready)
        fail("start became ready before both matrices were complete");
    }
    if (!takeA && !takeB)
      fail("input streams made no progress");
    tick(dut);
    if (takeA)
      ++aIndex;
    if (takeB)
      ++bIndex;
  }
  dut.a_valid = 0;
  dut.b_valid = 0;
  dut.start_valid = 1;
  dut.eval();
  if (!dut.start_ready)
    fail("start was rejected after complete loading");
  tick(dut);
  dut.start_valid = 0;

  const auto expected = golden(a, b, m, n, k);
  std::vector<int32_t> actual;
  bool stalled = false;
  int32_t stalledData = 0;
  for (unsigned cycle = 0; cycle < 10000 && actual.size() < expected.size(); ++cycle) {
    dut.c_ready = (cycle % 5) != 1 && (cycle % 5) != 2;
    dut.eval();
    if (stalled && (!dut.c_valid || static_cast<int32_t>(dut.c_data) != stalledData))
      fail("output payload changed under backpressure");
    stalled = dut.c_valid && !dut.c_ready;
    if (stalled)
      stalledData = static_cast<int32_t>(dut.c_data);
    if (dut.c_valid && dut.c_ready)
      actual.push_back(static_cast<int32_t>(dut.c_data));
    tick(dut);
  }
  dut.c_ready = 0;
  if (actual != expected)
    fail("matrix result mismatch");
}

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  VMatMulEngine dut;
  dut.reset = 1;
  dut.cfg_valid = 0;
  dut.a_valid = 0;
  dut.b_valid = 0;
  dut.start_valid = 0;
  dut.c_ready = 0;
  tick(dut);
  tick(dut);
  dut.reset = 0;

  dut.cfg_valid = 1;
  dut.cfg_m = 0;
  dut.cfg_n = 1;
  dut.cfg_k = 1;
  dut.eval();
  if (dut.cfg_ready)
    fail("zero-sized configuration was accepted");
  dut.cfg_m = NETWORK_ARRAY_M + 1;
  dut.cfg_n = 1;
  dut.cfg_k = 1;
  dut.eval();
  if (dut.cfg_ready)
    fail("oversized configuration was accepted");
  dut.cfg_valid = 0;

  constexpr int weightMinimum = -(1 << (NETWORK_WEIGHT_WIDTH - 1));
  constexpr int weightMaximum = (1 << (NETWORK_WEIGHT_WIDTH - 1)) - 1;
  runCase(dut, 1, 1, 1, {-128}, {static_cast<int8_t>(weightMaximum)});

  const int edgeM = std::min(3, NETWORK_ARRAY_M);
  const int edgeN = std::min(2, NETWORK_ARRAY_N);
  const int edgeK = std::min(5, NETWORK_ARRAY_MAX_K);
  std::vector<int8_t> edgeA(edgeM * edgeK);
  std::vector<int8_t> edgeB(edgeK * edgeN);
  for (size_t index = 0; index < edgeA.size(); ++index)
    edgeA[index] = static_cast<int8_t>((index * 29 + 7) % 255 - 127);
  constexpr int weightValues = weightMaximum - weightMinimum + 1;
  for (size_t index = 0; index < edgeB.size(); ++index)
    edgeB[index] = static_cast<int8_t>((index * 13 + 3) % weightValues + weightMinimum);
  runCase(dut, edgeM, edgeN, edgeK, edgeA, edgeB);

  std::mt19937 generator(2026);
  std::uniform_int_distribution<int> values(-128, 127);
  std::uniform_int_distribution<int> weights(weightMinimum, weightMaximum);
  std::vector<int8_t> fullA(NETWORK_ARRAY_M * NETWORK_ARRAY_MAX_K);
  std::vector<int8_t> fullB(NETWORK_ARRAY_MAX_K * NETWORK_ARRAY_N);
  for (auto &value : fullA)
    value = static_cast<int8_t>(values(generator));
  for (auto &value : fullB)
    value = static_cast<int8_t>(weights(generator));
  runCase(dut, NETWORK_ARRAY_M, NETWORK_ARRAY_N, NETWORK_ARRAY_MAX_K, fullA, fullB);

  // Exercise the real RTL engine as a 4x4 blocked implementation of a
  // 16x16x16 multiplication.  The budget includes configuration, compact
  // A/B loading, array fill/drain, output and deliberate output stalls.
  if (NETWORK_ARRAY_M == 4 && NETWORK_ARRAY_N == 4 && NETWORK_ARRAY_MAX_K >= 16) {
    constexpr int dimension = 16;
    std::vector<int8_t> largeA(dimension * dimension);
    std::vector<int8_t> largeB(dimension * dimension);
    for (auto &value : largeA)
      value = static_cast<int8_t>(values(generator));
    for (auto &value : largeB)
      value = static_cast<int8_t>(weights(generator));
    const uint64_t before = simulationCycles;
    for (int rowBase = 0; rowBase < dimension; rowBase += NETWORK_ARRAY_M) {
      for (int colBase = 0; colBase < dimension; colBase += NETWORK_ARRAY_N) {
        std::vector<int8_t> blockA(NETWORK_ARRAY_M * dimension);
        std::vector<int8_t> blockB(dimension * NETWORK_ARRAY_N);
        for (int row = 0; row < NETWORK_ARRAY_M; ++row)
          for (int depth = 0; depth < dimension; ++depth)
            blockA[row * dimension + depth] = largeA[(rowBase + row) * dimension + depth];
        for (int depth = 0; depth < dimension; ++depth)
          for (int col = 0; col < NETWORK_ARRAY_N; ++col)
            blockB[depth * NETWORK_ARRAY_N + col] = largeB[depth * dimension + colBase + col];
        runCase(dut, NETWORK_ARRAY_M, NETWORK_ARRAY_N, dimension, blockA, blockB);
      }
    }
    const uint64_t blockedCycles = simulationCycles - before;
    if (blockedCycles >= 4096)
      fail("16x16x16 blocked execution exceeded the 4096-cycle budget");
    std::printf("16x16x16 blocked execution: %llu cycles (<4096)\n",
                static_cast<unsigned long long>(blockedCycles));
  }

  std::printf("MatMulEngine int8 x int%d regression: PASS\n", NETWORK_WEIGHT_WIDTH);
  return 0;
}
