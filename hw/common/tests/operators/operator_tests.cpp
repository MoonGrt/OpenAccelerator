#include "operator_tests.hpp"
#include "../support/VerilatorClock.hpp"
#include "VOperatorTestTop.h"
#include "operator_golden.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

using openaccel::test::activate;
using openaccel::test::arithmeticShift;
using openaccel::test::clampValue;
using openaccel::test::requantize;
using openaccel::test::tick;

[[noreturn]] void fail(const char *operation, int64_t expected, int64_t actual) {
  std::fprintf(stderr, "%s mismatch: expected %lld, got %lld\n", operation,
               static_cast<long long>(expected), static_cast<long long>(actual));
  std::exit(1);
}

void testMac(VOperatorTestTop &dut) {
  constexpr std::array<int8_t, 7> operands{{-128, -127, -1, 0, 1, 126, 127}};
  constexpr std::array<int32_t, 5> accumulators{{std::numeric_limits<int32_t>::min(), -1234567, 0,
                                                 7654321, std::numeric_limits<int32_t>::max()}};
  for (int8_t lhs : operands)
    for (int8_t rhs : operands)
      for (int32_t acc : accumulators) {
        dut.mac_lhs = static_cast<uint8_t>(lhs);
        dut.mac_rhs = static_cast<uint8_t>(rhs);
        dut.mac_acc = static_cast<uint32_t>(acc);
        dut.eval();
        const uint32_t expected =
            static_cast<uint32_t>(acc) + static_cast<uint32_t>(static_cast<int32_t>(lhs) * rhs);
        if (static_cast<uint32_t>(dut.mac_result) != expected)
          fail("MAC", static_cast<int32_t>(expected), static_cast<int32_t>(dut.mac_result));
      }
}

void testDotProduct(VOperatorTestTop &dut) {
  constexpr std::array<std::array<int8_t, 4>, 4> left{
      {{{1, 2, 3, 4}}, {{-128, 127, -1, 1}}, {{0, 0, 0, 0}}, {{11, -7, 5, -3}}}};
  constexpr std::array<std::array<int8_t, 4>, 4> right{
      {{{4, 3, 2, 1}}, {{-1, 1, 127, -128}}, {{127, -128, 1, -1}}, {{-9, 6, -4, 2}}}};
  constexpr std::array<int32_t, 4> biases{{0, -19, 123456, -765432}};
  for (unsigned vector = 0; vector < left.size(); ++vector) {
    uint32_t packedLeft = 0;
    uint32_t packedRight = 0;
    int32_t expected = biases[vector];
    for (unsigned index = 0; index < 4; ++index) {
      packedLeft |= static_cast<uint32_t>(static_cast<uint8_t>(left[vector][index])) << (8 * index);
      packedRight |= static_cast<uint32_t>(static_cast<uint8_t>(right[vector][index]))
                     << (8 * index);
      expected += static_cast<int32_t>(left[vector][index]) * right[vector][index];
    }
    dut.dot_lhs = packedLeft;
    dut.dot_rhs = packedRight;
    dut.dot_bias = static_cast<uint32_t>(biases[vector]);
    dut.eval();
    if (static_cast<int32_t>(dut.dot_result) != expected)
      fail("dot product", expected, static_cast<int32_t>(dut.dot_result));
  }
}

int8_t activationLutGolden(int8_t quantized, unsigned mode) {
  const double value = static_cast<double>(quantized) / 16.0;
  double scaled = 0.0;
  if (mode == 0) {
    const double gelu = 0.5 * value *
                        (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) *
                                         (value + 0.044715 * value * value * value)));
    scaled = gelu * 16.0;
  } else if (mode == 1) {
    scaled = 128.0 / (1.0 + std::exp(-value));
  } else if (mode == 2) {
    scaled = 128.0 * std::tanh(value);
  } else {
    scaled = static_cast<double>(quantized) / (1.0 + std::exp(-value));
  }
  const int rounded = scaled < 0.0 ? static_cast<int>(std::ceil(scaled - 0.5))
                                   : static_cast<int>(std::floor(scaled + 0.5));
  return static_cast<int8_t>(std::max(-128, std::min(127, rounded)));
}

void testActivationLut(VOperatorTestTop &dut) {
  for (int value = -128; value <= 127; ++value)
    for (unsigned mode = 0; mode < 4; ++mode) {
      dut.lut_value = static_cast<uint8_t>(static_cast<int8_t>(value));
      dut.lut_mode = mode;
      dut.eval();
      const int8_t expected = activationLutGolden(static_cast<int8_t>(value), mode);
      const int8_t actual = static_cast<int8_t>(dut.lut_result);
      if (actual != expected)
        fail("activation LUT", expected, actual);
    }
}

void testRequantize(VOperatorTestTop &dut) {
  constexpr std::array<int32_t, 15> values{{std::numeric_limits<int32_t>::min(), -100000, -511,
                                            -256, -255, -129, -128, -1, 0, 1, 127, 128, 255, 100000,
                                            std::numeric_limits<int32_t>::max()}};
  for (int32_t value : values)
    for (unsigned shift = 0; shift < 64; ++shift)
      for (unsigned nearest = 0; nearest < 2; ++nearest)
        for (unsigned isUnsigned = 0; isUnsigned < 2; ++isUnsigned) {
          dut.quant_value = static_cast<uint32_t>(value);
          dut.quant_shift = shift;
          dut.quant_round_nearest = nearest;
          dut.quant_unsigned_output = isUnsigned;
          dut.eval();
          const uint8_t expected = requantize(value, shift, nearest, isUnsigned);
          if (static_cast<uint8_t>(dut.quant_result) != expected)
            fail("requantize", expected, dut.quant_result);
        }
}

void testActivation(VOperatorTestTop &dut) {
  constexpr std::array<uint8_t, 5> parameters{{0, 1, 6, 64, 127}};
  for (int value = -128; value <= 127; ++value)
    for (unsigned mode = 0; mode < 6; ++mode)
      for (uint8_t parameter : parameters) {
        dut.activation_value = static_cast<uint8_t>(static_cast<int8_t>(value));
        dut.activation_mode = mode;
        dut.activation_param = parameter;
        dut.eval();
        const int8_t expected = activate(static_cast<int8_t>(value), mode, parameter);
        const int8_t actual = static_cast<int8_t>(dut.activation_result);
        if (actual != expected)
          fail("activation", expected, actual);
      }
}

void testPool(VOperatorTestTop &dut) {
  constexpr std::array<std::array<int8_t, 4>, 8> vectors{{{{-128, -128, -128, -128}},
                                                          {{127, 127, 127, 127}},
                                                          {{-4, 7, 2, 6}},
                                                          {{-4, -7, -2, -6}},
                                                          {{-1, 0, 0, 0}},
                                                          {{1, 0, 0, 0}},
                                                          {{-128, 127, -128, 127}},
                                                          {{11, -3, 8, -9}}}};
  for (const auto &values : vectors)
    for (unsigned mode = 0; mode < 2; ++mode) {
      dut.pool_a = static_cast<uint8_t>(values[0]);
      dut.pool_b = static_cast<uint8_t>(values[1]);
      dut.pool_c = static_cast<uint8_t>(values[2]);
      dut.pool_d = static_cast<uint8_t>(values[3]);
      dut.pool_mode = mode;
      dut.eval();
      const int32_t sum = values[0] + values[1] + values[2] + values[3];
      const int8_t expected =
          mode ? static_cast<int8_t>(sum / 4) : *std::max_element(values.begin(), values.end());
      const int8_t actual = static_cast<int8_t>(dut.pool_result);
      if (actual != expected)
        fail("pool", expected, actual);
    }
}

void testElementwise(VOperatorTestTop &dut) {
  for (int lhs = -128; lhs <= 127; lhs += 7)
    for (int rhs = -128; rhs <= 127; rhs += 11)
      for (unsigned mode = 0; mode < 4; ++mode) {
        dut.element_lhs = static_cast<uint8_t>(static_cast<int8_t>(lhs));
        dut.element_rhs = static_cast<uint8_t>(static_cast<int8_t>(rhs));
        dut.element_mode = mode;
        dut.eval();
        int32_t expected = lhs + rhs;
        if (mode == 1)
          expected = lhs * rhs;
        else if (mode == 2)
          expected = std::max(lhs, rhs);
        else if (mode == 3)
          expected = std::min(lhs, rhs);
        if (static_cast<int32_t>(dut.element_result) != expected)
          fail("elementwise", expected, static_cast<int32_t>(dut.element_result));
      }
}

uint32_t pack4(const std::array<int8_t, 4> &values) {
  uint32_t packed = 0;
  for (unsigned index = 0; index < values.size(); ++index)
    packed |= static_cast<uint32_t>(static_cast<uint8_t>(values[index])) << (index * 8);
  return packed;
}

void testConvolution(VOperatorTestTop &dut) {
  constexpr std::array<std::array<int8_t, 4>, 5> inputs{{{{1, 2, 3, 4}},
                                                         {{-1, -2, -3, -4}},
                                                         {{-128, 127, 1, -1}},
                                                         {{0, 0, 0, 0}},
                                                         {{11, -9, 7, -5}}}};
  constexpr std::array<std::array<int8_t, 4>, 5> weights{{{{4, 3, 2, 1}},
                                                          {{-4, 3, -2, 1}},
                                                          {{-128, 127, -1, 1}},
                                                          {{127, 127, 127, 127}},
                                                          {{-8, 6, -4, 2}}}};
  constexpr std::array<int32_t, 5> biases{{0, -19, 27, 123456, -765432}};

  for (unsigned vector = 0; vector < inputs.size(); ++vector) {
    dut.conv_input_data = pack4(inputs[vector]);
    dut.conv_weight_data = pack4(weights[vector]);
    dut.conv_bias = static_cast<uint32_t>(biases[vector]);
    dut.eval();
    uint32_t expectedBits = static_cast<uint32_t>(biases[vector]);
    for (unsigned tap = 0; tap < 4; ++tap)
      expectedBits +=
          static_cast<uint32_t>(static_cast<int32_t>(inputs[vector][tap]) * weights[vector][tap]);
    const int32_t expected = static_cast<int32_t>(expectedBits);
    if (static_cast<int32_t>(dut.conv_result) != expected)
      fail("standard convolution", expected, static_cast<int32_t>(dut.conv_result));
    if (static_cast<int32_t>(dut.depthwise_result) != expected)
      fail("depthwise convolution", expected, static_cast<int32_t>(dut.depthwise_result));
    if (static_cast<int32_t>(dut.pointwise_result) != expected)
      fail("pointwise convolution", expected, static_cast<int32_t>(dut.pointwise_result));
    if (static_cast<int32_t>(dut.fully_connected_result) != expected)
      fail("fully connected", expected, static_cast<int32_t>(dut.fully_connected_result));
  }
}

std::array<int8_t, 9> readWindow(const VOperatorTestTop &dut) {
  return {{static_cast<int8_t>(dut.window_0), static_cast<int8_t>(dut.window_1),
           static_cast<int8_t>(dut.window_2), static_cast<int8_t>(dut.window_3),
           static_cast<int8_t>(dut.window_4), static_cast<int8_t>(dut.window_5),
           static_cast<int8_t>(dut.window_6), static_cast<int8_t>(dut.window_7),
           static_cast<int8_t>(dut.window_8)}};
}

void testWindowBuffer(VOperatorTestTop &dut) {
  dut.reset = 1;
  dut.window_input_valid = 0;
  dut.window_output_ready = 0;
  tick(dut);
  dut.reset = 0;

  for (int pixel = 0; pixel < 20; ++pixel) {
    dut.window_input_valid = 1;
    dut.window_input_data = static_cast<uint8_t>(static_cast<int8_t>(pixel - 10));
    dut.eval();
    if (!dut.window_input_ready)
      fail("window input ready", 1, 0);
    tick(dut);
  }
  dut.window_input_valid = 0;

  unsigned outputIndex = 0;
  for (unsigned row = 0; row < 2; ++row)
    for (unsigned col = 0; col < 3; ++col) {
      dut.window_output_ready = 0;
      dut.eval();
      if (!dut.window_output_valid)
        fail("window output valid", 1, 0);
      const auto stalled = readWindow(dut);
      for (unsigned tapRow = 0; tapRow < 3; ++tapRow)
        for (unsigned tapCol = 0; tapCol < 3; ++tapCol) {
          const int8_t expected = static_cast<int8_t>((row + tapRow) * 5 + col + tapCol - 10);
          const int8_t actual = stalled[tapRow * 3 + tapCol];
          if (actual != expected)
            fail("window payload", expected, actual);
        }
      tick(dut);
      if (!dut.window_output_valid || readWindow(dut) != stalled)
        fail("window stall stability", 1, 0);
      dut.window_output_ready = 1;
      tick(dut);
      ++outputIndex;
    }
  dut.window_output_ready = 0;
  dut.eval();
  if (dut.window_output_valid || !dut.window_input_ready)
    fail("window frame completion", 1, 0);
  if (outputIndex != 6)
    fail("window output count", 6, outputIndex);
}

void resetStatefulOperators(VOperatorTestTop &dut) {
  dut.window_input_valid = 0;
  dut.window_output_ready = 0;
  dut.gap_input_valid = 0;
  dut.gap_output_ready = 0;
  dut.fifo_input_valid = 0;
  dut.fifo_output_ready = 0;
  dut.concat_a_valid = 0;
  dut.concat_b_valid = 0;
  dut.concat_output_ready = 0;
  dut.flatten_input_valid = 0;
  dut.flatten_output_ready = 0;
  dut.layout_input_valid = 0;
  dut.layout_output_ready = 0;
  dut.layernorm_input_valid = 0;
  dut.layernorm_output_ready = 0;
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
}

void testGlobalAveragePool(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 5> values{{-9, -4, 2, 8, 10}};
  for (int8_t value : values) {
    dut.gap_input_valid = 1;
    dut.gap_input_data = static_cast<uint8_t>(value);
    dut.eval();
    if (!dut.gap_input_ready)
      fail("global average input ready", 1, 0);
    tick(dut);
  }
  dut.gap_input_valid = 0;
  dut.gap_output_ready = 0;
  dut.eval();
  if (!dut.gap_output_valid || static_cast<int8_t>(dut.gap_output_data) != 1)
    fail("global average", 1, static_cast<int8_t>(dut.gap_output_data));
  tick(dut);
  if (!dut.gap_output_valid || static_cast<int8_t>(dut.gap_output_data) != 1)
    fail("global average stall", 1, 0);
  dut.gap_output_ready = 1;
  tick(dut);
  if (dut.gap_output_valid || !dut.gap_input_ready)
    fail("global average completion", 1, 0);
}

void testFifo(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 4> values{{-128, -3, 9, 127}};
  for (int8_t value : values) {
    dut.fifo_input_valid = 1;
    dut.fifo_input_data = static_cast<uint8_t>(value);
    dut.eval();
    if (!dut.fifo_input_ready)
      fail("FIFO push ready", 1, 0);
    tick(dut);
  }
  dut.fifo_input_valid = 0;
  dut.eval();
  if (dut.fifo_input_ready)
    fail("FIFO full", 0, 1);
  for (int8_t expected : values) {
    dut.fifo_output_ready = 0;
    dut.eval();
    if (!dut.fifo_output_valid)
      fail("FIFO output valid", 1, 0);
    const int8_t stalled = static_cast<int8_t>(dut.fifo_output_data);
    if (stalled != expected)
      fail("FIFO order", expected, stalled);
    tick(dut);
    if (static_cast<int8_t>(dut.fifo_output_data) != stalled)
      fail("FIFO stall stability", stalled, static_cast<int8_t>(dut.fifo_output_data));
    dut.fifo_output_ready = 1;
    tick(dut);
  }
  dut.fifo_output_ready = 0;
  dut.eval();
  if (dut.fifo_output_valid || !dut.fifo_input_ready)
    fail("FIFO empty", 1, 0);
}

void testConcat(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 2> aValues{{11, 12}};
  constexpr std::array<int8_t, 3> bValues{{21, 22, 23}};
  constexpr std::array<int8_t, 5> expected{{11, 12, 21, 22, 23}};
  unsigned aIndex = 0;
  unsigned bIndex = 0;
  for (unsigned output = 0; output < expected.size(); ++output) {
    dut.concat_a_valid = aIndex < aValues.size();
    dut.concat_a_data = aIndex < aValues.size() ? static_cast<uint8_t>(aValues[aIndex]) : 0;
    dut.concat_b_valid = bIndex < bValues.size();
    dut.concat_b_data = bIndex < bValues.size() ? static_cast<uint8_t>(bValues[bIndex]) : 0;
    dut.concat_output_ready = 0;
    dut.eval();
    if (!dut.concat_output_valid)
      fail("concat output valid", 1, 0);
    const int8_t stalled = static_cast<int8_t>(dut.concat_output_data);
    if (stalled != expected[output])
      fail("concat order", expected[output], stalled);
    tick(dut);
    if (static_cast<int8_t>(dut.concat_output_data) != stalled)
      fail("concat stall stability", stalled, static_cast<int8_t>(dut.concat_output_data));
    dut.concat_output_ready = 1;
    dut.eval();
    const bool takeA = dut.concat_a_ready;
    const bool takeB = dut.concat_b_ready;
    tick(dut);
    if (takeA)
      ++aIndex;
    if (takeB)
      ++bIndex;
  }
  if (aIndex != 2 || bIndex != 3)
    fail("concat counts", 5, aIndex + bIndex);
}

void testFlatten(VOperatorTestTop &dut) {
  dut.flatten_input_valid = 1;
  dut.flatten_input_data = static_cast<uint8_t>(-37);
  dut.flatten_output_ready = 0;
  dut.eval();
  if (dut.flatten_input_ready || !dut.flatten_output_valid ||
      static_cast<int8_t>(dut.flatten_output_data) != -37)
    fail("flatten stalled pass-through", -37, static_cast<int8_t>(dut.flatten_output_data));
  dut.flatten_output_ready = 1;
  dut.eval();
  if (!dut.flatten_input_ready || !dut.flatten_output_valid)
    fail("flatten ready propagation", 1, 0);
  dut.flatten_input_valid = 0;
  dut.flatten_output_ready = 0;
}

void testLayoutConvert(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 8> chw{{1, 2, 3, 4, 11, 12, 13, 14}};
  constexpr std::array<int8_t, 8> hwc{{1, 11, 2, 12, 3, 13, 4, 14}};
  for (int8_t value : chw) {
    dut.layout_input_valid = 1;
    dut.layout_input_data = static_cast<uint8_t>(value);
    dut.eval();
    if (!dut.layout_input_ready)
      fail("layout input ready", 1, 0);
    tick(dut);
  }
  dut.layout_input_valid = 0;
  for (int8_t expected : hwc) {
    dut.layout_output_ready = 0;
    dut.eval();
    if (!dut.layout_output_valid)
      fail("layout output valid", 1, 0);
    const int8_t stalled = static_cast<int8_t>(dut.layout_output_data);
    if (stalled != expected)
      fail("layout CHW to HWC", expected, stalled);
    tick(dut);
    if (static_cast<int8_t>(dut.layout_output_data) != stalled)
      fail("layout stall stability", stalled, static_cast<int8_t>(dut.layout_output_data));
    dut.layout_output_ready = 1;
    tick(dut);
  }
  dut.layout_output_ready = 0;
  dut.eval();
  if (dut.layout_output_valid || !dut.layout_input_ready)
    fail("layout frame completion", 1, 0);
}

void testLayerNorm(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 4> values{{-3, -1, 1, 3}};
  constexpr std::array<int8_t, 4> expected{{-48, -16, 16, 48}};
  for (int8_t value : values) {
    dut.layernorm_input_valid = 1;
    dut.layernorm_input_data = static_cast<uint8_t>(value);
    dut.eval();
    if (!dut.layernorm_input_ready)
      fail("LayerNorm input ready", 1, 0);
    tick(dut);
  }
  dut.layernorm_input_valid = 0;
  unsigned waitCycles = 0;
  while (!dut.layernorm_output_valid && waitCycles < 8) {
    tick(dut);
    ++waitCycles;
  }
  if (!dut.layernorm_output_valid)
    fail("LayerNorm output latency", 1, 0);
  for (int8_t value : expected) {
    dut.layernorm_output_ready = 0;
    dut.eval();
    const int8_t stalled = static_cast<int8_t>(dut.layernorm_output_data);
    if (!dut.layernorm_output_valid || stalled != value)
      fail("LayerNorm value", value, stalled);
    tick(dut);
    if (static_cast<int8_t>(dut.layernorm_output_data) != stalled)
      fail("LayerNorm stall stability", stalled, static_cast<int8_t>(dut.layernorm_output_data));
    dut.layernorm_output_ready = 1;
    tick(dut);
  }
  dut.layernorm_output_ready = 0;
  dut.eval();
  if (dut.layernorm_output_valid || !dut.layernorm_input_ready)
    fail("LayerNorm completion", 1, 0);
}

} // namespace

void runOperatorTests(VOperatorTestTop &dut) {
  dut.clk = 0;
  dut.reset = 0;
  dut.window_input_valid = 0;
  dut.window_output_ready = 0;
  testMac(dut);
  testDotProduct(dut);
  testActivationLut(dut);
  testRequantize(dut);
  testActivation(dut);
  testPool(dut);
  testElementwise(dut);
  testConvolution(dut);
  testWindowBuffer(dut);
  testGlobalAveragePool(dut);
  testFifo(dut);
  testConcat(dut);
  testFlatten(dut);
  testLayoutConvert(dut);
  testLayerNorm(dut);
}
