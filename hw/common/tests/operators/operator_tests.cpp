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

void resetStatefulOperators(VOperatorTestTop &dut);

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

uint16_t packInt4(const std::array<int8_t, 4> &weights) {
  uint16_t packed = 0;
  for (unsigned index = 0; index < weights.size(); ++index)
    packed |= static_cast<uint16_t>(static_cast<uint8_t>(weights[index]) & 0x0fU) << (4 * index);
  return packed;
}

void testInt4DotProduct(VOperatorTestTop &dut) {
  constexpr std::array<std::array<int8_t, 4>, 5> activations{{{{1, 2, 3, 4}},
                                                              {{-128, 127, -1, 1}},
                                                              {{0, 0, 0, 0}},
                                                              {{11, -7, 5, -3}},
                                                              {{127, -128, 126, -127}}}};
  constexpr std::array<std::array<int8_t, 4>, 5> weights{
      {{{7, 3, -2, -8}}, {{-8, 7, -1, 1}}, {{7, -8, 1, -1}}, {{-7, 6, -4, 2}}, {{-8, -8, 7, 7}}}};
  constexpr std::array<int32_t, 5> biases{
      {0, -19, 123456, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()}};

  for (unsigned vector = 0; vector < activations.size(); ++vector) {
    uint32_t packedActivations = 0;
    uint32_t expectedBits = static_cast<uint32_t>(biases[vector]);
    for (unsigned index = 0; index < 4; ++index) {
      packedActivations |= static_cast<uint32_t>(static_cast<uint8_t>(activations[vector][index]))
                           << (8 * index);
      expectedBits += static_cast<uint32_t>(static_cast<int32_t>(activations[vector][index]) *
                                            weights[vector][index]);
    }
    dut.int4_lhs = packedActivations;
    dut.int4_weights = packInt4(weights[vector]);
    dut.int4_bias = static_cast<uint32_t>(biases[vector]);
    dut.eval();
    if (static_cast<uint32_t>(dut.int4_result) != expectedBits)
      fail("int8 x int4 dot product", static_cast<int32_t>(expectedBits),
           static_cast<int32_t>(dut.int4_result));
  }

  // Exhaust every signed activation/weight pair in element zero to catch
  // nibble sign-extension mistakes; the other packed elements remain zero.
  for (int activation = -128; activation <= 127; ++activation)
    for (int weight = -8; weight <= 7; ++weight) {
      dut.int4_lhs = static_cast<uint8_t>(static_cast<int8_t>(activation));
      dut.int4_weights = static_cast<uint8_t>(static_cast<int8_t>(weight)) & 0x0fU;
      dut.int4_bias = static_cast<uint32_t>(-31);
      dut.eval();
      const int32_t expected = -31 + activation * weight;
      if (static_cast<int32_t>(dut.int4_result) != expected)
        fail("int4 sign extension", expected, static_cast<int32_t>(dut.int4_result));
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

int8_t perChannelRequantizeGolden(int32_t value, int32_t multiplier, unsigned shift) {
  const int64_t product = static_cast<int64_t>(value) * multiplier;
  const uint64_t magnitude =
      product < 0 ? static_cast<uint64_t>(-product) : static_cast<uint64_t>(product);
  const uint64_t bias = shift == 0 ? 0 : (uint64_t{1} << (shift - 1));
  const int64_t scaled = shift == 0
                             ? product
                             : (product < 0 ? -static_cast<int64_t>((magnitude + bias) >> shift)
                                            : static_cast<int64_t>((magnitude + bias) >> shift));
  return static_cast<int8_t>(std::max<int64_t>(-128, std::min<int64_t>(127, scaled)));
}

void testPerChannelRequantize(VOperatorTestTop &dut) {
  constexpr std::array<int32_t, 11> values{{std::numeric_limits<int32_t>::min(), -100000, -129, -3,
                                            -1, 0, 1, 3, 127, 100000,
                                            std::numeric_limits<int32_t>::max()}};
  constexpr std::array<int32_t, 8> multipliers{{1, 3, 7, 127, 32767, -1, -13, -32768}};
  constexpr std::array<unsigned, 10> shifts{{0, 1, 2, 3, 7, 15, 31, 32, 47, 63}};
  for (int32_t value : values)
    for (int32_t multiplier : multipliers)
      for (unsigned shift : shifts) {
        dut.channel_quant_value = static_cast<uint32_t>(value);
        dut.channel_quant_multiplier = static_cast<uint32_t>(multiplier);
        dut.channel_quant_shift = shift;
        dut.eval();
        const int8_t expected = perChannelRequantizeGolden(value, multiplier, shift);
        const int8_t actual = static_cast<int8_t>(dut.channel_quant_result);
        if (actual != expected)
          fail("per-channel requantize", expected, actual);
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

uint64_t packDepthwiseChannels(const std::array<std::array<int8_t, 4>, 2> &values) {
  uint64_t packed = 0;
  for (unsigned lane = 0; lane < values.size(); ++lane)
    for (unsigned tap = 0; tap < values[lane].size(); ++tap)
      packed |= static_cast<uint64_t>(static_cast<uint8_t>(values[lane][tap]))
                << ((lane * values[lane].size() + tap) * 8);
  return packed;
}

uint64_t packDepthwiseBiases(const std::array<int32_t, 2> &biases) {
  return static_cast<uint32_t>(biases[0]) |
         (static_cast<uint64_t>(static_cast<uint32_t>(biases[1])) << 32);
}

int32_t depthwiseLaneResult(uint64_t packed, unsigned lane) {
  return static_cast<int32_t>(static_cast<uint32_t>(packed >> (lane * 32)));
}

std::array<int32_t, 2> depthwiseGolden(const std::array<std::array<int8_t, 4>, 2> &inputs,
                                       const std::array<std::array<int8_t, 4>, 2> &weights,
                                       const std::array<int32_t, 2> &biases, unsigned mask) {
  std::array<int32_t, 2> result{};
  for (unsigned lane = 0; lane < result.size(); ++lane) {
    uint32_t bits = static_cast<uint32_t>(biases[lane]);
    for (unsigned tap = 0; tap < inputs[lane].size(); ++tap)
      bits += static_cast<uint32_t>(static_cast<int32_t>(inputs[lane][tap]) * weights[lane][tap]);
    result[lane] = mask & (1u << lane) ? static_cast<int32_t>(bits) : 0;
  }
  return result;
}

void testChannelParallelDepthwise(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<std::array<int8_t, 4>, 2> firstInputs{
      {{{-128, 127, 3, -5}}, {{11, -7, 5, -3}}}};
  constexpr std::array<std::array<int8_t, 4>, 2> firstWeights{{{{-1, 1, 7, -8}}, {{-9, 6, -4, 2}}}};
  constexpr std::array<int32_t, 2> firstBiases{{17, -31}};
  const auto firstExpected = depthwiseGolden(firstInputs, firstWeights, firstBiases, 0x3);

  dut.channel_depthwise_input_valid = 1;
  dut.channel_depthwise_input_data = packDepthwiseChannels(firstInputs);
  dut.channel_depthwise_weight_data = packDepthwiseChannels(firstWeights);
  dut.channel_depthwise_bias_data = packDepthwiseBiases(firstBiases);
  dut.channel_depthwise_lane_mask = 0x3;
  dut.channel_depthwise_output_ready = 0;
  dut.eval();
  if (!dut.channel_depthwise_input_ready)
    fail("channel depthwise initial ready", 1, 0);
  tick(dut);

  dut.eval();
  const uint64_t firstOutput = dut.channel_depthwise_output_data;
  if (!dut.channel_depthwise_output_valid ||
      depthwiseLaneResult(firstOutput, 0) != firstExpected[0] ||
      depthwiseLaneResult(firstOutput, 1) != firstExpected[1])
    fail("channel depthwise parallel result", firstExpected[0],
         depthwiseLaneResult(firstOutput, 0));

  // A full output stage backpressures the next input and retains both lanes.
  constexpr std::array<std::array<int8_t, 4>, 2> secondInputs{
      {{{1, 2, 3, 4}}, {{127, 127, 127, 127}}}};
  constexpr std::array<std::array<int8_t, 4>, 2> secondWeights{
      {{{4, 3, 2, 1}}, {{-128, -128, -128, -128}}}};
  constexpr std::array<int32_t, 2> secondBiases{{-19, 12345}};
  dut.channel_depthwise_input_data = packDepthwiseChannels(secondInputs);
  dut.channel_depthwise_weight_data = packDepthwiseChannels(secondWeights);
  dut.channel_depthwise_bias_data = packDepthwiseBiases(secondBiases);
  dut.channel_depthwise_lane_mask = 0x1;
  dut.eval();
  if (dut.channel_depthwise_input_ready)
    fail("channel depthwise input backpressure", 0, 1);
  tick(dut);
  if (!dut.channel_depthwise_output_valid || dut.channel_depthwise_output_data != firstOutput)
    fail("channel depthwise stall stability", firstOutput, dut.channel_depthwise_output_data);

  // Consume and replace in one cycle. The masked tail lane must be zero.
  const auto secondExpected = depthwiseGolden(secondInputs, secondWeights, secondBiases, 0x1);
  dut.channel_depthwise_output_ready = 1;
  dut.eval();
  if (!dut.channel_depthwise_input_ready)
    fail("channel depthwise elastic replacement", 1, 0);
  tick(dut);
  if (!dut.channel_depthwise_output_valid ||
      depthwiseLaneResult(dut.channel_depthwise_output_data, 0) != secondExpected[0] ||
      depthwiseLaneResult(dut.channel_depthwise_output_data, 1) != 0)
    fail("channel depthwise lane mask", secondExpected[0],
         depthwiseLaneResult(dut.channel_depthwise_output_data, 0));

  dut.channel_depthwise_input_valid = 0;
  tick(dut);
  dut.channel_depthwise_output_ready = 0;
  dut.eval();
  if (dut.channel_depthwise_output_valid || !dut.channel_depthwise_input_ready)
    fail("channel depthwise completion", 1, 0);

  // Reset abandons an unconsumed result and restores input readiness.
  dut.channel_depthwise_input_valid = 1;
  dut.channel_depthwise_lane_mask = 0x3;
  tick(dut);
  dut.channel_depthwise_input_valid = 0;
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.eval();
  if (dut.channel_depthwise_output_valid || !dut.channel_depthwise_input_ready)
    fail("channel depthwise reset", 1, 0);
}

void testMixedPrecisionDotProduct(VOperatorTestTop &dut) {
  constexpr std::array<int8_t, 4> activations{{-128, 127, 11, -7}};
  constexpr std::array<int8_t, 4> denseWeights{{127, -128, 23, -19}};
  constexpr std::array<int8_t, 4> compactWeights{{-8, 7, -3, 2}};
  constexpr int32_t bias = -12345;

  uint32_t packedActivations = 0;
  uint32_t packedDense = 0;
  for (unsigned index = 0; index < activations.size(); ++index) {
    packedActivations |= static_cast<uint32_t>(static_cast<uint8_t>(activations[index]))
                         << (8 * index);
    packedDense |= static_cast<uint32_t>(static_cast<uint8_t>(denseWeights[index])) << (8 * index);
  }
  dut.mixed_lhs = packedActivations;
  dut.mixed_dense_weights = packedDense;
  dut.mixed_compact_weights = packInt4(compactWeights);
  dut.mixed_bias = static_cast<uint32_t>(bias);

  for (unsigned useInt4 = 0; useInt4 < 2; ++useInt4) {
    uint32_t expectedBits = static_cast<uint32_t>(bias);
    for (unsigned index = 0; index < activations.size(); ++index) {
      const int8_t weight = useInt4 ? compactWeights[index] : denseWeights[index];
      expectedBits += static_cast<uint32_t>(static_cast<int32_t>(activations[index]) * weight);
    }
    dut.mixed_use_int4 = useInt4;
    dut.eval();
    if (static_cast<uint32_t>(dut.mixed_result) != expectedBits)
      fail(useInt4 ? "mixed dot int4 mode" : "mixed dot int8 mode",
           static_cast<int32_t>(expectedBits), static_cast<int32_t>(dut.mixed_result));
  }
}

void testSparse2of4DotProduct(VOperatorTestTop &dut) {
  constexpr std::array<int8_t, 4> activations{{-128, 127, 11, -7}};
  constexpr std::array<int8_t, 4> denseWeights{{19, -23, 31, -37}};
  constexpr std::array<std::array<unsigned, 2>, 6> canonicalPatterns{
      {{{0, 1}}, {{0, 2}}, {{0, 3}}, {{1, 2}}, {{1, 3}}, {{2, 3}}}};
  constexpr int32_t bias = -12345;

  dut.sparse_lhs = pack4(activations);
  dut.sparse_dense_weights = pack4(denseWeights);
  dut.sparse_bias = static_cast<uint32_t>(bias);

  // Dense compatibility mode ignores sparse metadata and computes all four
  // products, including accumulator wraparound semantics.
  dut.sparse_use_2of4 = 0;
  dut.sparse_indices = 0x0f;
  dut.sparse_compact_weights = 0xffff;
  dut.eval();
  uint32_t denseExpected = static_cast<uint32_t>(bias);
  for (unsigned index = 0; index < activations.size(); ++index)
    denseExpected +=
        static_cast<uint32_t>(static_cast<int32_t>(activations[index]) * denseWeights[index]);
  if (!dut.sparse_pattern_valid || static_cast<uint32_t>(dut.sparse_result) != denseExpected)
    fail("2:4 dense compatibility", static_cast<int32_t>(denseExpected),
         static_cast<int32_t>(dut.sparse_result));

  // Exercise every canonical 2-of-4 pattern. Sparse weight zero belongs to
  // index zero in the encoding, and sparse weight one belongs to index one.
  for (unsigned pattern = 0; pattern < canonicalPatterns.size(); ++pattern) {
    const auto indices = canonicalPatterns[pattern];
    const std::array<int8_t, 2> weights{
        {static_cast<int8_t>(-128 + pattern), static_cast<int8_t>(127 - pattern)}};
    dut.sparse_use_2of4 = 1;
    dut.sparse_indices = indices[0] | (indices[1] << 2);
    dut.sparse_compact_weights = static_cast<uint16_t>(static_cast<uint8_t>(weights[0])) |
                                 (static_cast<uint16_t>(static_cast<uint8_t>(weights[1])) << 8);
    dut.eval();
    uint32_t expected = static_cast<uint32_t>(bias);
    expected += static_cast<uint32_t>(static_cast<int32_t>(activations[indices[0]]) * weights[0]);
    expected += static_cast<uint32_t>(static_cast<int32_t>(activations[indices[1]]) * weights[1]);
    if (!dut.sparse_pattern_valid || static_cast<uint32_t>(dut.sparse_result) != expected)
      fail("canonical 2:4 sparse dot", static_cast<int32_t>(expected),
           static_cast<int32_t>(dut.sparse_result));
  }

  // Equal or descending indices are non-canonical. They are rejected without
  // performing a partial MAC, which makes malformed weight blobs deterministic.
  for (uint8_t indices : {uint8_t{0x0}, uint8_t{0x5}, uint8_t{0x1}, uint8_t{0xb}}) {
    dut.sparse_indices = indices;
    dut.eval();
    if (dut.sparse_pattern_valid || static_cast<int32_t>(dut.sparse_result) != bias)
      fail("invalid 2:4 sparse pattern", bias, static_cast<int32_t>(dut.sparse_result));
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
  dut.channel_depthwise_input_valid = 0;
  dut.channel_depthwise_input_data = 0;
  dut.channel_depthwise_weight_data = 0;
  dut.channel_depthwise_bias_data = 0;
  dut.channel_depthwise_lane_mask = 0;
  dut.channel_depthwise_output_ready = 0;
  dut.fifo_input_valid = 0;
  dut.fifo_output_ready = 0;
  dut.arbiter_input_valid = 0;
  dut.arbiter_input_data = 0;
  dut.arbiter_output_ready = 0;
  dut.tensor_clear = 0;
  dut.tensor_write_valid = 0;
  dut.tensor_write_address = 0;
  dut.tensor_write_data = 0;
  dut.tensor_read_address = 0;
  dut.reference_write_valid = 0;
  dut.reference_write_address = 0;
  dut.reference_write_data = 0;
  dut.reference_read_address = 0;
  dut.reference_consumer_release = 0;
  dut.concat_a_valid = 0;
  dut.concat_b_valid = 0;
  dut.concat_output_ready = 0;
  dut.flatten_input_valid = 0;
  dut.flatten_output_ready = 0;
  dut.layout_input_valid = 0;
  dut.layout_output_ready = 0;
  dut.split_input_valid = 0;
  dut.split_input_data = 0;
  dut.split_output_ready = 0;
  dut.layernorm_input_valid = 0;
  dut.layernorm_output_ready = 0;
  dut.rmsnorm_input_valid = 0;
  dut.rmsnorm_output_ready = 0;
  dut.masked_softmax_input_valid = 0;
  dut.masked_softmax_input_mask = 0;
  dut.masked_softmax_output_ready = 0;
  dut.rope_input_valid = 0;
  dut.rope_input_even = 0;
  dut.rope_input_odd = 0;
  dut.rope_input_cos = 0;
  dut.rope_input_sin = 0;
  dut.rope_output_ready = 0;
  dut.embedding_parameter_valid = 0;
  dut.embedding_parameter_data = 0;
  dut.embedding_token_valid = 0;
  dut.embedding_token_id = 0;
  dut.embedding_output_ready = 0;
  dut.kv_clear = 0;
  dut.kv_append_valid = 0;
  dut.kv_append_key = 0;
  dut.kv_append_value = 0;
  dut.kv_read_valid = 0;
  dut.kv_read_is_value = 0;
  dut.kv_read_token = 0;
  dut.kv_read_element = 0;
  dut.kv_response_ready = 0;
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
}

uint16_t packTensorAddresses(const std::array<unsigned, 4> &addresses) {
  uint16_t packed = 0;
  for (unsigned port = 0; port < addresses.size(); ++port)
    packed |= static_cast<uint16_t>(addresses[port] & 0xfU) << (4 * port);
  return packed;
}

uint32_t packTensorData(const std::array<int8_t, 4> &values) {
  uint32_t packed = 0;
  for (unsigned port = 0; port < values.size(); ++port)
    packed |= static_cast<uint32_t>(static_cast<uint8_t>(values[port])) << (8 * port);
  return packed;
}

void testTensorBuffer(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);

  // Reset and clear never acknowledge a request. Outside those phases every
  // idle port advertises capacity, even when another port is not valid.
  dut.tensor_write_address = packTensorAddresses({{0, 0, 0, 0}});
  dut.eval();
  if (dut.tensor_write_ready != 0xf || dut.tensor_transaction_valid)
    fail("tensor buffer reset state", 0xf, dut.tensor_write_ready);
  dut.tensor_clear = 1;
  dut.eval();
  if (dut.tensor_write_ready != 0)
    fail("tensor buffer clear gate", 0, dut.tensor_write_ready);
  tick(dut);
  dut.tensor_clear = 0;

  // Ports 0 and 1 target bank zero (addresses 0 and 4). Port zero wins while
  // ports 2 and 3 update independent banks in the same cycle.
  dut.tensor_write_valid = 0xf;
  dut.tensor_write_address = packTensorAddresses({{0, 4, 1, 2}});
  dut.tensor_write_data = packTensorData({{10, 20, 30, 40}});
  dut.eval();
  if (dut.tensor_write_ready != 0xd || !dut.tensor_write_conflict)
    fail("tensor buffer bank arbitration", 0xd, dut.tensor_write_ready);
  tick(dut);

  // Retry the losing address, then overwrite address zero. The overwrite is
  // accepted but must not make the transaction complete early.
  dut.tensor_write_valid = 0x2;
  dut.tensor_write_address = packTensorAddresses({{0, 4, 0, 0}});
  dut.tensor_write_data = packTensorData({{0, 20, 0, 0}});
  dut.eval();
  if ((dut.tensor_write_ready & 0x2) == 0 || dut.tensor_write_conflict)
    fail("tensor buffer conflict retry", 0x2, dut.tensor_write_ready);
  tick(dut);
  dut.tensor_write_valid = 0x1;
  dut.tensor_write_address = packTensorAddresses({{0, 0, 0, 0}});
  dut.tensor_write_data = packTensorData({{99, 0, 0, 0}});
  tick(dut);
  if (dut.tensor_transaction_valid)
    fail("tensor buffer duplicate completion", 0, 1);

  auto writeRow = [&](unsigned base) {
    dut.tensor_write_valid = 0xf;
    dut.tensor_write_address = packTensorAddresses({{base, base + 1, base + 2, base + 3}});
    dut.tensor_write_data = packTensorData(
        {{static_cast<int8_t>(base), static_cast<int8_t>(base + 1),
          static_cast<int8_t>(base + 2), static_cast<int8_t>(base + 3)}});
    dut.eval();
    if (dut.tensor_write_ready != 0xf || dut.tensor_write_conflict)
      fail("tensor buffer cross-bank write", 0xf, dut.tensor_write_ready);
    tick(dut);
  };
  writeRow(4);
  writeRow(8);
  writeRow(12);
  if (dut.tensor_transaction_valid)
    fail("tensor buffer early publish", 0, 1);

  dut.tensor_write_valid = 0x1;
  dut.tensor_write_address = packTensorAddresses({{3, 0, 0, 0}});
  dut.tensor_write_data = packTensorData({{3, 0, 0, 0}});
  tick(dut);
  dut.tensor_write_valid = 0;
  dut.eval();
  if (!dut.tensor_transaction_valid || dut.tensor_write_ready != 0)
    fail("tensor buffer transaction publish", 1, dut.tensor_transaction_valid);

  // Both asynchronous read ports address independent banks. Address zero
  // retains its overwritten value and address four retains the retried value.
  dut.tensor_read_address = static_cast<uint8_t>(0 | (4 << 4));
  dut.eval();
  if (static_cast<int8_t>(dut.tensor_read_data & 0xffU) != 99 ||
      static_cast<int8_t>((dut.tensor_read_data >> 8) & 0xffU) != 4)
    fail("tensor buffer parallel read", 99, static_cast<int8_t>(dut.tensor_read_data));
  dut.tensor_read_address = static_cast<uint8_t>(15 | (3 << 4));
  dut.eval();
  if (static_cast<int8_t>(dut.tensor_read_data & 0xffU) != 15 ||
      static_cast<int8_t>((dut.tensor_read_data >> 8) & 0xffU) != 3)
    fail("tensor buffer tail read", 15, static_cast<int8_t>(dut.tensor_read_data));

  // Clear publishes a new transaction without clearing physical data. Fill a
  // complete second tensor in four cycles, then reset a partial third one.
  dut.tensor_clear = 1;
  tick(dut);
  dut.tensor_clear = 0;
  for (unsigned base = 0; base < 16; base += 4)
    writeRow(base);
  dut.tensor_write_valid = 0;
  dut.eval();
  if (!dut.tensor_transaction_valid)
    fail("tensor buffer continuous transaction", 1, 0);

  dut.tensor_clear = 1;
  tick(dut);
  dut.tensor_clear = 0;
  dut.tensor_write_valid = 0x1;
  dut.tensor_write_address = packTensorAddresses({{7, 0, 0, 0}});
  tick(dut);
  dut.tensor_write_valid = 0;
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.eval();
  if (dut.tensor_transaction_valid || dut.tensor_write_ready != 0xf)
    fail("tensor buffer partial reset", 0xf, dut.tensor_write_ready);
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

void testRoundRobinArbiter(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr uint32_t packedData = 11u | (22u << 8) | (33u << 16);
  constexpr std::array<unsigned, 4> expectedPorts{{0, 1, 2, 0}};
  constexpr std::array<uint8_t, 3> expectedData{{11, 22, 33}};
  dut.arbiter_input_valid = 0x7;
  dut.arbiter_input_data = packedData;

  for (unsigned port : expectedPorts) {
    dut.arbiter_output_ready = 0;
    dut.eval();
    if (!dut.arbiter_output_valid || dut.arbiter_output_index != port)
      fail("round-robin selection", port, dut.arbiter_output_index);
    if (dut.arbiter_output_data != expectedData[port])
      fail("round-robin payload", expectedData[port], dut.arbiter_output_data);
    if (dut.arbiter_input_ready != 0)
      fail("round-robin stalled ready", 0, dut.arbiter_input_ready);

    const uint8_t stalled = dut.arbiter_output_data;
    tick(dut);
    if (dut.arbiter_output_index != port || dut.arbiter_output_data != stalled)
      fail("round-robin stall stability", stalled, dut.arbiter_output_data);

    dut.arbiter_output_ready = 1;
    dut.eval();
    if (dut.arbiter_input_ready != (1u << port))
      fail("round-robin selected ready", 1u << port, dut.arbiter_input_ready);
    tick(dut);
  }

  // A sparse request must still be found when the next priority port is idle.
  dut.arbiter_input_valid = 0x4;
  dut.arbiter_output_ready = 0;
  dut.eval();
  if (!dut.arbiter_output_valid || dut.arbiter_output_index != 2 || dut.arbiter_output_data != 33)
    fail("round-robin sparse request", 2, dut.arbiter_output_index);

  // Reset restores deterministic port-zero priority.
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.arbiter_input_valid = 0x7;
  dut.eval();
  if (dut.arbiter_output_index != 0 || dut.arbiter_output_data != 11)
    fail("round-robin reset priority", 0, dut.arbiter_output_index);
  dut.arbiter_input_valid = 0;
}

void testReferenceCountBuffer(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 4> values{{-7, 11, 42, -128}};
  for (unsigned address = 0; address < values.size(); ++address) {
    dut.reference_write_valid = 1;
    dut.reference_write_address = address;
    dut.reference_write_data = static_cast<uint8_t>(values[address]);
    dut.eval();
    if (!dut.reference_write_ready)
      fail("reference buffer write ready", 1, 0);
    tick(dut);
  }
  dut.reference_write_valid = 0;
  dut.reference_read_address = 0u | (2u << 2) | (3u << 4);
  dut.eval();
  if (dut.reference_consumer_valid != 0x7 || dut.reference_write_ready)
    fail("reference buffer publish", 0x7, dut.reference_consumer_valid);
  const uint32_t expected = static_cast<uint8_t>(values[0]) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(values[2])) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(values[3])) << 16);
  if ((static_cast<uint32_t>(dut.reference_read_data) & 0x00ffffffu) != expected)
    fail("reference buffer multi-read", expected,
         static_cast<uint32_t>(dut.reference_read_data) & 0x00ffffffu);

  dut.reference_consumer_release = 0x2;
  tick(dut);
  dut.reference_consumer_release = 0;
  dut.eval();
  if (dut.reference_consumer_valid != 0x5 || dut.reference_write_ready)
    fail("reference buffer partial release", 0x5, dut.reference_consumer_valid);
  if ((static_cast<uint32_t>(dut.reference_read_data) & 0x00ffffffu) != expected)
    fail("reference buffer retained data", expected,
         static_cast<uint32_t>(dut.reference_read_data) & 0x00ffffffu);

  dut.reference_consumer_release = 0x5;
  tick(dut);
  dut.reference_consumer_release = 0;
  dut.eval();
  if (dut.reference_consumer_valid != 0 || !dut.reference_write_ready)
    fail("reference buffer final release", 0, dut.reference_consumer_valid);

  // Reset abandons a partially written tensor and restarts its element count.
  dut.reference_write_valid = 1;
  for (unsigned address = 0; address < 2; ++address) {
    dut.reference_write_address = address;
    dut.reference_write_data = address + 1;
    tick(dut);
  }
  dut.reference_write_valid = 0;
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.eval();
  if (dut.reference_consumer_valid != 0 || !dut.reference_write_ready)
    fail("reference buffer reset", 0, dut.reference_consumer_valid);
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

uint8_t splitLaneData(const VOperatorTestTop &dut, unsigned lane) {
  return static_cast<uint8_t>((dut.split_output_data >> (lane * 8)) & 0xffu);
}

void runSplitTransaction(VOperatorTestTop &dut, const std::array<int8_t, 6> &input) {
  for (unsigned index = 0; index < input.size(); ++index) {
    const unsigned selectedLane = index % 3 == 0 ? 0 : 1;
    const unsigned otherLane = selectedLane ^ 1u;
    const uint8_t expected = static_cast<uint8_t>(input[index]);

    dut.split_input_valid = 1;
    dut.split_input_data = expected;

    // A ready output that is not selected must not consume the input. The
    // selected valid and payload remain stable for an arbitrary stall cycle.
    dut.split_output_ready = 1u << otherLane;
    dut.eval();
    if (dut.split_input_ready || dut.split_output_valid != (1u << selectedLane))
      fail("split independent backpressure", 1u << selectedLane, dut.split_output_valid);
    const uint8_t stalled = splitLaneData(dut, selectedLane);
    if (stalled != expected)
      fail("split stalled payload", expected, stalled);
    tick(dut);
    if (dut.split_output_valid != (1u << selectedLane) ||
        splitLaneData(dut, selectedLane) != stalled)
      fail("split stall stability", stalled, splitLaneData(dut, selectedLane));

    dut.split_output_ready = 1u << selectedLane;
    dut.eval();
    if (!dut.split_input_ready || dut.split_output_valid != (1u << selectedLane))
      fail("split selected ready", 1, dut.split_input_ready);
    tick(dut);
  }
  dut.split_input_valid = 0;
  dut.split_output_ready = 0;
  dut.eval();
  if (dut.split_output_valid)
    fail("split transaction completion", 0, dut.split_output_valid);
}

void testSplit(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  runSplitTransaction(dut, {{10, 11, 12, 20, 21, 22}});

  // The element counter wraps after one tensor, so a second tensor starts at
  // output zero without a reset.
  runSplitTransaction(dut, {{-1, -2, -3, -4, -5, -6}});

  // Reset abandons a partial tensor and restores the first split partition.
  dut.split_input_valid = 1;
  dut.split_output_ready = 0x3;
  dut.split_input_data = 31;
  tick(dut);
  dut.split_input_data = 32;
  tick(dut);
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.split_output_ready = 0;
  dut.split_input_data = 99;
  dut.eval();
  if (dut.split_output_valid != 0x1 || splitLaneData(dut, 0) != 99)
    fail("split reset position", 1, dut.split_output_valid);
  dut.split_input_valid = 0;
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

void testRmsNorm(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 4> values{{-8, -4, 4, 8}};
  constexpr std::array<int8_t, 4> gammas{{64, 32, 96, -64}};
  constexpr std::array<int8_t, 4> expected{{-21, -5, 15, -21}};

  for (unsigned index = 0; index < values.size(); ++index) {
    dut.rmsnorm_input_valid = 1;
    dut.rmsnorm_input_data = static_cast<uint8_t>(values[index]);
    dut.rmsnorm_input_gamma = static_cast<uint8_t>(gammas[index]);
    dut.eval();
    if (!dut.rmsnorm_input_ready)
      fail("RMSNorm input ready", 1, 0);
    tick(dut);
  }
  dut.rmsnorm_input_valid = 0;

  for (int8_t value : expected) {
    dut.rmsnorm_output_ready = 0;
    dut.eval();
    if (!dut.rmsnorm_output_valid)
      fail("RMSNorm output valid", 1, 0);
    const int8_t stalled = static_cast<int8_t>(dut.rmsnorm_output_data);
    if (stalled != value)
      fail("RMSNorm value", value, stalled);
    // Changing the live parameter input must not change a stalled output: gamma
    // was captured alongside the corresponding sample.
    dut.rmsnorm_input_gamma = static_cast<uint8_t>(-127);
    tick(dut);
    if (static_cast<int8_t>(dut.rmsnorm_output_data) != stalled)
      fail("RMSNorm stall stability", stalled, static_cast<int8_t>(dut.rmsnorm_output_data));
    dut.rmsnorm_output_ready = 1;
    tick(dut);
  }
  dut.rmsnorm_output_ready = 0;
  dut.eval();
  if (dut.rmsnorm_output_valid || !dut.rmsnorm_input_ready)
    fail("RMSNorm completion", 1, 0);

  // A zero vector exercises the denominator clamp and a second transaction
  // without reset.
  for (unsigned index = 0; index < values.size(); ++index) {
    dut.rmsnorm_input_valid = 1;
    dut.rmsnorm_input_data = 0;
    dut.rmsnorm_input_gamma = 127;
    tick(dut);
  }
  dut.rmsnorm_input_valid = 0;
  for (unsigned index = 0; index < values.size(); ++index) {
    dut.rmsnorm_output_ready = 1;
    dut.eval();
    if (!dut.rmsnorm_output_valid || static_cast<int8_t>(dut.rmsnorm_output_data) != 0)
      fail("RMSNorm zero vector", 0, static_cast<int8_t>(dut.rmsnorm_output_data));
    tick(dut);
  }
  dut.rmsnorm_output_ready = 0;
}

void testMaskedSoftmax(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 4> values{{16, 0, -16, 32}};
  constexpr std::array<bool, 4> masks{{true, false, true, true}};
  constexpr std::array<int8_t, 4> expected{{33, 0, 4, 90}};

  for (unsigned index = 0; index < values.size(); ++index) {
    dut.masked_softmax_input_valid = 1;
    dut.masked_softmax_input_data = static_cast<uint8_t>(values[index]);
    dut.masked_softmax_input_mask = masks[index];
    dut.eval();
    if (!dut.masked_softmax_input_ready)
      fail("masked Softmax input ready", 1, 0);
    tick(dut);
  }
  dut.masked_softmax_input_valid = 0;

  unsigned waitCycles = 0;
  while (!dut.masked_softmax_output_valid && waitCycles < values.size() + 2) {
    tick(dut);
    ++waitCycles;
  }
  if (!dut.masked_softmax_output_valid)
    fail("masked Softmax output latency", 1, 0);

  for (int8_t value : expected) {
    dut.masked_softmax_output_ready = 0;
    dut.eval();
    if (!dut.masked_softmax_output_valid)
      fail("masked Softmax output valid", 1, 0);
    const int8_t stalled = static_cast<int8_t>(dut.masked_softmax_output_data);
    if (stalled != value)
      fail("masked Softmax value", value, stalled);
    tick(dut);
    if (!dut.masked_softmax_output_valid ||
        static_cast<int8_t>(dut.masked_softmax_output_data) != stalled)
      fail("masked Softmax stall stability", stalled,
           static_cast<int8_t>(dut.masked_softmax_output_data));
    dut.masked_softmax_output_ready = 1;
    tick(dut);
  }
  dut.masked_softmax_output_ready = 0;

  // The all-masked case must not divide by zero and produces a complete zero
  // row. This also verifies that a second transaction needs no reset.
  for (unsigned index = 0; index < values.size(); ++index) {
    dut.masked_softmax_input_valid = 1;
    dut.masked_softmax_input_data = static_cast<uint8_t>(values[index]);
    dut.masked_softmax_input_mask = 0;
    tick(dut);
  }
  dut.masked_softmax_input_valid = 0;
  waitCycles = 0;
  while (!dut.masked_softmax_output_valid && waitCycles < values.size() + 2) {
    tick(dut);
    ++waitCycles;
  }
  if (!dut.masked_softmax_output_valid)
    fail("masked Softmax all-masked latency", 1, 0);
  for (unsigned index = 0; index < values.size(); ++index) {
    dut.masked_softmax_output_ready = 1;
    dut.eval();
    if (!dut.masked_softmax_output_valid ||
        static_cast<int8_t>(dut.masked_softmax_output_data) != 0)
      fail("masked Softmax all-masked row", 0, static_cast<int8_t>(dut.masked_softmax_output_data));
    tick(dut);
  }
  dut.masked_softmax_output_ready = 0;
}

int8_t ropeGolden(int32_t value) {
  constexpr int32_t fractionBits = 14;
  constexpr int32_t bias = 1 << (fractionBits - 1);
  const int32_t magnitude = value < 0 ? -value : value;
  const int32_t roundedMagnitude = (magnitude + bias) >> fractionBits;
  const int32_t rounded = value < 0 ? -roundedMagnitude : roundedMagnitude;
  return static_cast<int8_t>(std::max(-128, std::min(127, rounded)));
}

void testRotaryPositionEmbedding(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  struct TestVector {
    int8_t even;
    int8_t odd;
    int16_t cosine;
    int16_t sine;
  };
  constexpr std::array<TestVector, 6> vectors{{
      {23, -17, 16384, 0},       // Identity rotation.
      {23, -17, 0, 16384},       // Positive quarter turn.
      {16, -8, 11585, 11585},    // Approximate 45-degree rotation.
      {-16, 8, 11585, 11585},    // Signed symmetric case.
      {1, 0, 8192, 0},           // Positive half rounds away from zero.
      {127, 127, 16384, -16384}, // Saturates the even result.
  }};

  for (const auto &vector : vectors) {
    const int32_t evenAccumulator = static_cast<int32_t>(vector.even) * vector.cosine -
                                    static_cast<int32_t>(vector.odd) * vector.sine;
    const int32_t oddAccumulator = static_cast<int32_t>(vector.even) * vector.sine +
                                   static_cast<int32_t>(vector.odd) * vector.cosine;
    const int8_t expectedEven = ropeGolden(evenAccumulator);
    const int8_t expectedOdd = ropeGolden(oddAccumulator);

    dut.rope_input_valid = 1;
    dut.rope_input_even = static_cast<uint8_t>(vector.even);
    dut.rope_input_odd = static_cast<uint8_t>(vector.odd);
    dut.rope_input_cos = static_cast<uint16_t>(vector.cosine);
    dut.rope_input_sin = static_cast<uint16_t>(vector.sine);
    dut.eval();
    if (!dut.rope_input_ready)
      fail("RoPE input ready", 1, 0);
    tick(dut);
    dut.rope_input_valid = 0;

    dut.rope_output_ready = 0;
    dut.eval();
    if (!dut.rope_output_valid)
      fail("RoPE output valid", 1, 0);
    const int8_t stalledEven = static_cast<int8_t>(dut.rope_output_even);
    const int8_t stalledOdd = static_cast<int8_t>(dut.rope_output_odd);
    if (stalledEven != expectedEven)
      fail("RoPE even", expectedEven, stalledEven);
    if (stalledOdd != expectedOdd)
      fail("RoPE odd", expectedOdd, stalledOdd);

    // Live operands and coefficients may change while stalled without changing
    // the registered output pair.
    dut.rope_input_even = static_cast<uint8_t>(-128);
    dut.rope_input_odd = 127;
    dut.rope_input_cos = 0;
    dut.rope_input_sin = 0;
    tick(dut);
    if (!dut.rope_output_valid || static_cast<int8_t>(dut.rope_output_even) != stalledEven ||
        static_cast<int8_t>(dut.rope_output_odd) != stalledOdd)
      fail("RoPE stall stability", stalledEven, static_cast<int8_t>(dut.rope_output_even));

    dut.rope_output_ready = 1;
    tick(dut);
    dut.rope_output_ready = 0;
    dut.eval();
    if (dut.rope_output_valid || !dut.rope_input_ready)
      fail("RoPE completion", 1, 0);
  }

  // Reset abandons a pending output and returns the elastic stage to ready.
  dut.rope_input_valid = 1;
  dut.rope_input_even = 7;
  dut.rope_input_odd = 9;
  dut.rope_input_cos = 16384;
  dut.rope_input_sin = 0;
  tick(dut);
  dut.rope_input_valid = 0;
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.eval();
  if (dut.rope_output_valid || !dut.rope_input_ready)
    fail("RoPE reset", 1, 0);
}

void testEmbeddingLookup(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);
  constexpr std::array<int8_t, 12> table{{-12, -11, -10, 1, 2, 3, 10, 20, 30, 127, -128, 0}};

  // Token traffic is blocked until every row-major table element is loaded.
  dut.embedding_token_valid = 1;
  dut.embedding_token_id = 1;
  dut.eval();
  if (dut.embedding_token_ready || dut.embedding_table_loaded)
    fail("embedding pre-load gate", 0, dut.embedding_token_ready);
  dut.embedding_token_valid = 0;

  for (unsigned index = 0; index < table.size(); ++index) {
    dut.embedding_parameter_valid = 1;
    dut.embedding_parameter_data = static_cast<uint8_t>(table[index]);
    dut.eval();
    if (!dut.embedding_parameter_ready)
      fail("embedding parameter ready", 1, 0);
    tick(dut);
    if (index + 1 < table.size() && dut.embedding_table_loaded)
      fail("embedding early table publish", 0, 1);
  }
  dut.embedding_parameter_valid = 0;
  dut.eval();
  if (!dut.embedding_table_loaded || dut.embedding_parameter_ready)
    fail("embedding table completion", 1, dut.embedding_table_loaded);

  // An invalid token is reported and is never accepted.
  dut.embedding_token_valid = 1;
  dut.embedding_token_id = 4;
  dut.eval();
  if (!dut.embedding_token_error || dut.embedding_token_ready)
    fail("embedding invalid token", 1, dut.embedding_token_error);
  dut.embedding_token_valid = 0;

  auto checkToken = [&](uint16_t token, const std::array<int8_t, 3> &expected) {
    dut.embedding_token_valid = 1;
    dut.embedding_token_id = token;
    dut.eval();
    if (!dut.embedding_token_ready || dut.embedding_token_error)
      fail("embedding token acceptance", 1, dut.embedding_token_ready);
    tick(dut);
    dut.embedding_token_valid = 0;

    for (unsigned index = 0; index < expected.size(); ++index) {
      dut.embedding_output_ready = 0;
      dut.eval();
      if (!dut.embedding_output_valid)
        fail("embedding output valid", 1, 0);
      const int8_t stalled = static_cast<int8_t>(dut.embedding_output_data);
      if (stalled != expected[index])
        fail("embedding value", expected[index], stalled);
      if (dut.embedding_output_index != index || dut.embedding_output_last != (index == 2))
        fail("embedding output position", index, dut.embedding_output_index);

      dut.embedding_token_id = 3;
      dut.embedding_parameter_data = static_cast<uint8_t>(-99);
      tick(dut);
      if (!dut.embedding_output_valid ||
          static_cast<int8_t>(dut.embedding_output_data) != stalled ||
          dut.embedding_output_index != index)
        fail("embedding stall stability", stalled, static_cast<int8_t>(dut.embedding_output_data));

      dut.embedding_output_ready = 1;
      tick(dut);
    }
    dut.embedding_output_ready = 0;
    dut.eval();
    if (dut.embedding_output_valid || !dut.embedding_token_ready)
      fail("embedding transaction completion", 1, dut.embedding_token_ready);
  };

  checkToken(2, {{10, 20, 30}});
  checkToken(0, {{-12, -11, -10}});

  // Reset invalidates the table without requiring physical memory clearing.
  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.eval();
  if (dut.embedding_table_loaded || !dut.embedding_parameter_ready || dut.embedding_output_valid)
    fail("embedding reset", 0, dut.embedding_table_loaded);
}

void testKvTensorBuffer(VOperatorTestTop &dut) {
  resetStatefulOperators(dut);

  // Uncommitted tokens are not visible to readers.
  dut.kv_read_valid = 1;
  dut.kv_read_token = 0;
  dut.kv_read_element = 0;
  dut.eval();
  if (!dut.kv_read_error || dut.kv_read_ready)
    fail("KV empty read", 1, dut.kv_read_error);
  dut.kv_read_valid = 0;

  constexpr std::array<int8_t, 12> keys{{1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 32, 33}};
  constexpr std::array<int8_t, 12> values{
      {-1, -2, -3, -11, -12, -13, -21, -22, -23, -31, -32, -33}};
  for (unsigned index = 0; index < keys.size(); ++index) {
    dut.kv_append_valid = 1;
    dut.kv_append_key = static_cast<uint8_t>(keys[index]);
    dut.kv_append_value = static_cast<uint8_t>(values[index]);
    dut.eval();
    if (!dut.kv_append_ready)
      fail("KV append ready", 1, 0);
    tick(dut);
    const unsigned expectedVisible = (index + 1) / 3;
    if (dut.kv_visible_tokens != expectedVisible)
      fail("KV token visibility", expectedVisible, dut.kv_visible_tokens);
  }
  dut.kv_append_valid = 0;
  dut.eval();
  if (!dut.kv_full || dut.kv_append_ready || dut.kv_visible_tokens != 4)
    fail("KV full", 1, dut.kv_full);

  auto readElement = [&](bool valueBank, unsigned token, unsigned element, int8_t expected,
                         bool stall) {
    dut.kv_read_valid = 1;
    dut.kv_read_is_value = valueBank;
    dut.kv_read_token = token;
    dut.kv_read_element = element;
    dut.eval();
    if (!dut.kv_read_ready || dut.kv_read_error)
      fail("KV read request", 1, dut.kv_read_ready);
    tick(dut);
    dut.kv_read_valid = 0;
    dut.kv_response_ready = 0;
    dut.eval();
    if (!dut.kv_response_valid || static_cast<int8_t>(dut.kv_response_data) != expected)
      fail("KV response", expected, static_cast<int8_t>(dut.kv_response_data));
    if (stall) {
      dut.kv_read_token = 0;
      dut.kv_read_element = 0;
      dut.kv_read_is_value = !valueBank;
      tick(dut);
      if (!dut.kv_response_valid || static_cast<int8_t>(dut.kv_response_data) != expected)
        fail("KV response stall", expected, static_cast<int8_t>(dut.kv_response_data));
    }
    dut.kv_response_ready = 1;
    tick(dut);
    dut.kv_response_ready = 0;
  };

  readElement(false, 2, 1, 22, true);
  readElement(true, 3, 2, -33, false);

  // Clear abandons a pending response and starts a fresh logical window.
  dut.kv_read_valid = 1;
  dut.kv_read_is_value = 0;
  dut.kv_read_token = 1;
  dut.kv_read_element = 0;
  tick(dut);
  dut.kv_read_valid = 0;
  dut.kv_clear = 1;
  tick(dut);
  dut.kv_clear = 0;
  dut.eval();
  if (dut.kv_visible_tokens != 0 || dut.kv_full || dut.kv_response_valid || !dut.kv_append_ready)
    fail("KV clear", 0, dut.kv_visible_tokens);

  for (unsigned index = 0; index < 3; ++index) {
    dut.kv_append_valid = 1;
    dut.kv_append_key = static_cast<uint8_t>(40 + index);
    dut.kv_append_value = static_cast<uint8_t>(-40 - static_cast<int>(index));
    tick(dut);
  }
  dut.kv_append_valid = 0;
  dut.eval();
  if (dut.kv_visible_tokens != 1)
    fail("KV reuse after clear", 1, dut.kv_visible_tokens);
  readElement(false, 0, 2, 42, false);

  dut.reset = 1;
  tick(dut);
  dut.reset = 0;
  dut.eval();
  if (dut.kv_visible_tokens != 0 || dut.kv_response_valid || !dut.kv_append_ready)
    fail("KV reset", 0, dut.kv_visible_tokens);
}

} // namespace

void runOperatorTests(VOperatorTestTop &dut) {
  dut.clk = 0;
  dut.reset = 0;
  dut.window_input_valid = 0;
  dut.window_output_ready = 0;
  testMac(dut);
  testDotProduct(dut);
  testInt4DotProduct(dut);
  testMixedPrecisionDotProduct(dut);
  testSparse2of4DotProduct(dut);
  testActivationLut(dut);
  testRequantize(dut);
  testPerChannelRequantize(dut);
  testActivation(dut);
  testPool(dut);
  testElementwise(dut);
  testConvolution(dut);
  testChannelParallelDepthwise(dut);
  testWindowBuffer(dut);
  testGlobalAveragePool(dut);
  testFifo(dut);
  testRoundRobinArbiter(dut);
  testTensorBuffer(dut);
  testReferenceCountBuffer(dut);
  testConcat(dut);
  testFlatten(dut);
  testLayoutConvert(dut);
  testSplit(dut);
  testLayerNorm(dut);
  testRmsNorm(dut);
  testMaskedSoftmax(dut);
  testRotaryPositionEmbedding(dut);
  testEmbeddingLookup(dut);
  testKvTensorBuffer(dut);
}
