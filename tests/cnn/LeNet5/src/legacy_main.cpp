#include "VLeNet5.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr unsigned kKernelCount = 2550;
static constexpr unsigned kWeightCount = 41640;
static constexpr unsigned kBiasCount = 236;
static constexpr unsigned kShiftCount = 4;

#if VM_TRACE
static VerilatedVcdC *wave = nullptr;
static uint64_t sim_time = 0;
static void dump_wave() { if (wave) wave->dump(sim_time++); }
static void close_wave() {
  if (wave) { wave->close(); delete wave; wave = nullptr; }
}
#else
static void dump_wave() {}
static void close_wave() {}
#endif

static void tick(VLeNet5 &top) {
  top.clk = 0; top.eval(); dump_wave();
  top.clk = 1; top.eval(); dump_wave();
}

template <typename T>
static std::vector<T> load_binary(const std::string &path, size_t count) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open " + path);
  std::vector<T> result(count);
  input.read(reinterpret_cast<char *>(result.data()), result.size() * sizeof(T));
  if (input.gcount() != static_cast<std::streamsize>(result.size() * sizeof(T)) ||
      input.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("wrong file size: " + path);
  return result;
}

static uint32_t read_be32(const uint8_t *value) {
  return (uint32_t(value[0]) << 24) | (uint32_t(value[1]) << 16) |
         (uint32_t(value[2]) << 8) | uint32_t(value[3]);
}

struct Mnist {
  std::vector<uint8_t> images;
  std::vector<uint8_t> labels;
  unsigned count = 0;
};

static Mnist load_mnist(const std::string &root) {
  auto images = load_binary<uint8_t>(root + "/t10k-images.idx3-ubyte", 7840016);
  auto labels = load_binary<uint8_t>(root + "/t10k-labels.idx1-ubyte", 10008);
  if (read_be32(images.data()) != 2051 || read_be32(images.data() + 4) != 10000 ||
      read_be32(images.data() + 8) != 28 || read_be32(images.data() + 12) != 28 ||
      read_be32(labels.data()) != 2049 || read_be32(labels.data() + 4) != 10000)
    throw std::runtime_error("invalid MNIST IDX header");
  Mnist result;
  result.count = 10000;
  result.images.assign(images.begin() + 16, images.end());
  result.labels.assign(labels.begin() + 8, labels.end());
  return result;
}

static int8_t quantize_pixel(uint8_t value) {
  return static_cast<int8_t>((unsigned(value) * 127 + 127) / 255);
}

static int8_t activate(int64_t value, uint8_t shift) {
  if (value <= 0) return 0;
  if (shift) value = (value + (int64_t(1) << (shift - 1))) >> shift;
  return static_cast<int8_t>(std::min<int64_t>(value, 127));
}

struct Parameters {
  std::vector<int8_t> kernels;
  std::vector<int8_t> weights;
  std::vector<int32_t> biases;
  std::vector<uint8_t> shifts;
};

static Parameters load_parameters_blob(const std::string &path) {
  auto blob = load_binary<uint8_t>(path, 45152);
  size_t cursor = 0;
  auto align = [&]() { cursor = (cursor + 3) & ~size_t(3); };
  auto int8_tensor = [&](size_t count) {
    align(); std::vector<int8_t> value(count);
    for (size_t i = 0; i < count; ++i) value[i] = static_cast<int8_t>(blob[cursor++]);
    return value;
  };
  auto int32_tensor = [&](size_t count) {
    align(); std::vector<int32_t> value(count);
    for (size_t i = 0; i < count; ++i) {
      value[i] = static_cast<int32_t>(uint32_t(blob[cursor]) |
          (uint32_t(blob[cursor + 1]) << 8) | (uint32_t(blob[cursor + 2]) << 16) |
          (uint32_t(blob[cursor + 3]) << 24));
      cursor += 4;
    }
    return value;
  };
  auto byte_tensor = [&](size_t count) {
    align(); std::vector<uint8_t> value(count);
    for (size_t i = 0; i < count; ++i) value[i] = blob[cursor++];
    return value;
  };
  Parameters result;
  auto conv1 = int8_tensor(150); auto bias1 = int32_tensor(6); auto shift1 = byte_tensor(1);
  auto conv2 = int8_tensor(2400); auto bias2 = int32_tensor(16); auto shift2 = byte_tensor(1);
  auto fc1 = int8_tensor(30720); auto bias3 = int32_tensor(120); auto shift3 = byte_tensor(1);
  auto fc2 = int8_tensor(10080); auto bias4 = int32_tensor(84); auto shift4 = byte_tensor(1);
  auto fc3 = int8_tensor(840); auto bias5 = int32_tensor(10);
  result.kernels.insert(result.kernels.end(), conv1.begin(), conv1.end());
  result.kernels.insert(result.kernels.end(), conv2.begin(), conv2.end());
  result.weights.insert(result.weights.end(), fc1.begin(), fc1.end());
  result.weights.insert(result.weights.end(), fc2.begin(), fc2.end());
  result.weights.insert(result.weights.end(), fc3.begin(), fc3.end());
  for (auto *part : {&bias1, &bias2, &bias3, &bias4, &bias5})
    result.biases.insert(result.biases.end(), part->begin(), part->end());
  result.shifts = {shift1[0], shift2[0], shift3[0], shift4[0]};
  return result;
}

static std::array<int32_t, 10> golden(const uint8_t *pixels,
                                      const Parameters &parameters) {
  std::array<int8_t, 784> image{};
  std::array<int8_t, 3456> conv1{};
  std::array<int8_t, 864> pool1{};
  std::array<int8_t, 1024> conv2{};
  std::array<int8_t, 256> pool2{};
  std::array<int8_t, 120> fc1{};
  std::array<int8_t, 84> fc2{};
  std::array<int32_t, 10> scores{};
  for (unsigned i = 0; i < image.size(); ++i) image[i] = quantize_pixel(pixels[i]);
  for (unsigned oc = 0; oc < 6; ++oc)
    for (unsigned row = 0; row < 24; ++row)
      for (unsigned col = 0; col < 24; ++col) {
        int64_t sum = parameters.biases[oc];
        for (unsigned kr = 0; kr < 5; ++kr)
          for (unsigned kc = 0; kc < 5; ++kc)
            sum += int32_t(image[(row + kr) * 28 + col + kc]) *
                   int32_t(parameters.kernels[oc * 25 + kr * 5 + kc]);
        conv1[oc * 576 + row * 24 + col] = activate(sum, parameters.shifts[0]);
      }
  for (unsigned oc = 0; oc < 6; ++oc)
    for (unsigned row = 0; row < 12; ++row)
      for (unsigned col = 0; col < 12; ++col) {
        int8_t value = conv1[oc * 576 + row * 48 + col * 2];
        value = std::max(value, conv1[oc * 576 + row * 48 + col * 2 + 1]);
        value = std::max(value, conv1[oc * 576 + row * 48 + col * 2 + 24]);
        value = std::max(value, conv1[oc * 576 + row * 48 + col * 2 + 25]);
        pool1[oc * 144 + row * 12 + col] = value;
      }
  for (unsigned oc = 0; oc < 16; ++oc)
    for (unsigned row = 0; row < 8; ++row)
      for (unsigned col = 0; col < 8; ++col) {
        int64_t sum = parameters.biases[6 + oc];
        for (unsigned ic = 0; ic < 6; ++ic)
          for (unsigned kr = 0; kr < 5; ++kr)
            for (unsigned kc = 0; kc < 5; ++kc)
              sum += int32_t(pool1[ic * 144 + (row + kr) * 12 + col + kc]) *
                     int32_t(parameters.kernels[150 + oc * 150 + ic * 25 + kr * 5 + kc]);
        conv2[oc * 64 + row * 8 + col] = activate(sum, parameters.shifts[1]);
      }
  for (unsigned oc = 0; oc < 16; ++oc)
    for (unsigned row = 0; row < 4; ++row)
      for (unsigned col = 0; col < 4; ++col) {
        int8_t value = conv2[oc * 64 + row * 16 + col * 2];
        value = std::max(value, conv2[oc * 64 + row * 16 + col * 2 + 1]);
        value = std::max(value, conv2[oc * 64 + row * 16 + col * 2 + 8]);
        value = std::max(value, conv2[oc * 64 + row * 16 + col * 2 + 9]);
        pool2[oc * 16 + row * 4 + col] = value;
      }
  for (unsigned out = 0; out < 120; ++out) {
    int64_t sum = parameters.biases[22 + out];
    for (unsigned in = 0; in < 256; ++in)
      sum += int32_t(pool2[in]) * int32_t(parameters.weights[out * 256 + in]);
    fc1[out] = activate(sum, parameters.shifts[2]);
  }
  for (unsigned out = 0; out < 84; ++out) {
    int64_t sum = parameters.biases[142 + out];
    for (unsigned in = 0; in < 120; ++in)
      sum += int32_t(fc1[in]) * int32_t(parameters.weights[30720 + out * 120 + in]);
    fc2[out] = activate(sum, parameters.shifts[3]);
  }
  for (unsigned out = 0; out < 10; ++out) {
    int64_t sum = parameters.biases[226 + out];
    for (unsigned in = 0; in < 84; ++in)
      sum += int32_t(fc2[in]) * int32_t(parameters.weights[40800 + out * 84 + in]);
    scores[out] = static_cast<int32_t>(sum);
  }
  return scores;
}

static int fail(const std::string &message) {
  std::fprintf(stderr, "LeNet5 regression: FAIL: %s\n", message.c_str());
  close_wave();
  return 1;
}

template <typename SetValid, typename SetData, typename IsReady>
static bool send_stream(VLeNet5 &top, size_t count, SetValid set_valid,
                        SetData set_data, IsReady ready) {
  for (size_t index = 0; index < count; ++index) {
    set_data(index); set_valid(1); top.eval();
    unsigned timeout = 0;
    while (!ready()) { tick(top); if (++timeout > 10000) return false; }
    tick(top);
  }
  set_valid(0);
  return true;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  const std::string root = argc > 1 ? argv[1] : ".";
  const std::string base = root + "/tests/cnn/LeNet5";
  try {
    Parameters parameters = load_parameters_blob(base + "/params/parameters.bin");
    Mnist mnist = load_mnist(root + "/tests/data/MNIST");
    std::array<unsigned, 10> sample{};
    sample.fill(mnist.count);
    for (unsigned i = 0; i < mnist.count; ++i)
      if (sample[mnist.labels[i]] == mnist.count) sample[mnist.labels[i]] = i;

    VLeNet5 top;
#if VM_TRACE
    if (argc > 2 && argv[2][0] != '\0') {
      Verilated::traceEverOn(true); wave = new VerilatedVcdC;
      top.trace(wave, 99); wave->open(argv[2]);
      std::printf("VCD waveform: %s\n", argv[2]);
    }
#endif
    top.reset = 1; top.EN = 0;
    top.kernel_valid = top.weight_valid = top.bias_valid = top.shift_valid = 0;
    top.input_valid = 0; top.score_ready = 0; top.output_ready = 0;
    tick(top); tick(top); top.reset = 0;

    top.EN = 1; top.input_valid = 1; top.input_data = 0; top.eval();
    if (top.input_ready) return fail("accepted image before parameters were loaded");
    top.input_valid = 0; top.EN = 0;

    if (!send_stream(top, kKernelCount, [&](int v){ top.kernel_valid = v; },
        [&](size_t i){ top.kernel_data = uint8_t(parameters.kernels[i]); },
        [&](){ return top.kernel_ready; })) return fail("kernel stream timeout");
    top.EN = 1; top.input_valid = 1; top.eval();
    if (top.input_ready) return fail("accepted image with an incomplete parameter set");
    top.input_valid = 0; top.EN = 0;
    if (!send_stream(top, kWeightCount, [&](int v){ top.weight_valid = v; },
        [&](size_t i){ top.weight_data = uint8_t(parameters.weights[i]); },
        [&](){ return top.weight_ready; })) return fail("weight stream timeout");
    if (!send_stream(top, kBiasCount, [&](int v){ top.bias_valid = v; },
        [&](size_t i){ top.bias_data = uint32_t(parameters.biases[i]); },
        [&](){ return top.bias_ready; })) return fail("bias stream timeout");
    if (!send_stream(top, kShiftCount, [&](int v){ top.shift_valid = v; },
        [&](size_t i){ top.shift_data = parameters.shifts[i]; },
        [&](){ return top.shift_ready; })) return fail("shift stream timeout");

    top.EN = 1;
    for (unsigned label = 0; label < 10; ++label) {
      const unsigned index = sample[label];
      const uint8_t *pixels = &mnist.images[index * 784];
      const auto expected = golden(pixels, parameters);
      std::array<int32_t, 10> actual{};
      if (!send_stream(top, 784, [&](int v){ top.input_valid = v; },
          [&](size_t i){ top.input_data = uint8_t(quantize_pixel(pixels[i])); },
          [&](){ return top.input_ready; })) return fail("input stream timeout");

      unsigned got = 0;
      for (unsigned cycle = 0; cycle < 1000000 && got < 10; ++cycle) {
        top.score_ready = (cycle % 5) != 1; top.eval();
        if (top.score_valid && top.score_ready) {
          if (top.score_index != got) return fail("score index/order mismatch");
          actual[got] = int32_t(top.score_data);
          ++got;
        }
        tick(top);
      }
      if (got != 10) return fail("score timeout");
      for (unsigned score = 0; score < 10; ++score)
        if (actual[score] != expected[score]) {
          std::fprintf(stderr, "actual:");
          for (auto value : actual) std::fprintf(stderr, " %d", value);
          std::fprintf(stderr, "\nexpected:");
          for (auto value : expected) std::fprintf(stderr, " %d", value);
          std::fprintf(stderr, "\n");
          return fail("score mismatch for label " + std::to_string(label) +
                      " index " + std::to_string(score));
        }
      const unsigned expected_class = unsigned(std::max_element(expected.begin(), expected.end()) - expected.begin());
      unsigned timeout = 0;
      top.output_ready = 0;
      while (!top.output_valid) { tick(top); if (++timeout > 1000) return fail("class timeout"); }
      if (top.output_payload != expected_class || expected_class != label)
        return fail("class mismatch for MNIST label " + std::to_string(label));
      tick(top); tick(top);
      if (!top.output_valid) return fail("class was not held under backpressure");
      top.output_ready = 1; tick(top); top.output_ready = 0;
    }

    // Reset must invalidate parameters. Reload a zero model to cover reset
    // recovery and the lowest-index rule when all ten logits are tied.
    top.reset = 1; tick(top); top.reset = 0; top.eval();
    if (!top.kernel_ready || !top.weight_ready || !top.bias_ready || !top.shift_ready || top.input_ready)
      return fail("reset did not restore parameter-loading state");
    if (!send_stream(top, kKernelCount, [&](int v){ top.kernel_valid = v; },
        [&](size_t){ top.kernel_data = 0; }, [&](){ return top.kernel_ready; }) ||
        !send_stream(top, kWeightCount, [&](int v){ top.weight_valid = v; },
        [&](size_t){ top.weight_data = 0; }, [&](){ return top.weight_ready; }) ||
        !send_stream(top, kBiasCount, [&](int v){ top.bias_valid = v; },
        [&](size_t){ top.bias_data = 0; }, [&](){ return top.bias_ready; }) ||
        !send_stream(top, kShiftCount, [&](int v){ top.shift_valid = v; },
        [&](size_t){ top.shift_data = 0; }, [&](){ return top.shift_ready; }))
      return fail("zero-model reload timeout");
    top.EN = 1;
    if (!send_stream(top, 784, [&](int v){ top.input_valid = v; },
        [&](size_t){ top.input_data = 0; }, [&](){ return top.input_ready; }))
      return fail("zero-image stream timeout");
    for (unsigned score = 0, timeout = 0; score < 10;) {
      top.score_ready = (timeout % 4) != 0; top.eval();
      if (top.score_valid && top.score_ready) {
        if (top.score_index != score || int32_t(top.score_data) != 0)
          return fail("zero-model score/tie regression mismatch");
        ++score;
      }
      tick(top);
      if (++timeout > 1000000) return fail("zero-model score timeout");
    }
    top.score_ready = 0; top.output_ready = 1;
    unsigned tie_timeout = 0;
    while (!top.output_valid) { tick(top); if (++tie_timeout > 1000) return fail("tie class timeout"); }
    if (top.output_payload != 0) return fail("equal logits did not select class zero");
    tick(top);
    std::puts("LeNet5 int8 regression: PASS 10/10 classes, exact logits, reset and tie cases");
    top.final(); close_wave(); return 0;
  } catch (const std::exception &error) {
    return fail(error.what());
  }
}
