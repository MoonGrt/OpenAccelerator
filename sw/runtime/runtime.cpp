#include "openaccel/runtime.h"
#include "VOpenAccelNetwork.h"
#include "network_metadata.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

class Sha256 {
public:
  Sha256() { reset(); }

  void update(const uint8_t *data, size_t size) {
    for (size_t index = 0; index < size; ++index) {
      block_[used_++] = data[index];
      bit_count_ += 8;
      if (used_ == block_.size()) {
        transform();
        used_ = 0;
      }
    }
  }

  std::string finish() {
    const uint64_t original_bits = bit_count_;
    block_[used_++] = 0x80;
    if (used_ > 56) {
      while (used_ < 64)
        block_[used_++] = 0;
      transform();
      used_ = 0;
    }
    while (used_ < 56)
      block_[used_++] = 0;
    for (int shift = 56; shift >= 0; shift -= 8)
      block_[used_++] = static_cast<uint8_t>(original_bits >> shift);
    transform();
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (uint32_t value : state_)
      output << std::setw(8) << value;
    reset();
    return output.str();
  }

private:
  static uint32_t rotate(uint32_t value, unsigned count) {
    return (value >> count) | (value << (32 - count));
  }

  void reset() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    block_.fill(0);
    used_ = 0;
    bit_count_ = 0;
  }

  void transform() {
    static constexpr std::array<uint32_t, 64> constants{
        {0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
         0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
         0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
         0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
         0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
         0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
         0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
         0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
         0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
         0xc67178f2u}};
    std::array<uint32_t, 64> words{};
    for (unsigned index = 0; index < 16; ++index) {
      const unsigned offset = index * 4;
      words[index] = (uint32_t(block_[offset]) << 24) | (uint32_t(block_[offset + 1]) << 16) |
                     (uint32_t(block_[offset + 2]) << 8) | block_[offset + 3];
    }
    for (unsigned index = 16; index < 64; ++index) {
      const uint32_t x = words[index - 15];
      const uint32_t y = words[index - 2];
      const uint32_t s0 = rotate(x, 7) ^ rotate(x, 18) ^ (x >> 3);
      const uint32_t s1 = rotate(y, 17) ^ rotate(y, 19) ^ (y >> 10);
      words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (unsigned index = 0; index < 64; ++index) {
      const uint32_t s1 = rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25);
      const uint32_t choose = (e & f) ^ (~e & g);
      const uint32_t first = h + s1 + choose + constants[index] + words[index];
      const uint32_t s0 = rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22);
      const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t second = s0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + first;
      d = c;
      c = b;
      b = a;
      a = first + second;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> block_{};
  size_t used_ = 0;
  uint64_t bit_count_ = 0;
};

bool load_file(const std::string &path, std::vector<uint8_t> *result, std::string *error) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    *error = "cannot open " + path;
    return false;
  }
  const std::streamsize size = input.tellg();
  if (size < 0) {
    *error = "cannot size " + path;
    return false;
  }
  input.seekg(0);
  result->resize(static_cast<size_t>(size));
  if (size && !input.read(reinterpret_cast<char *>(result->data()), size)) {
    *error = "cannot read " + path;
    return false;
  }
  return true;
}

std::string digest(const std::vector<uint8_t> &contents) {
  Sha256 sha;
  sha.update(contents.data(), contents.size());
  return sha.finish();
}

} // namespace

struct oa_model {
  std::unique_ptr<VOpenAccelNetwork> top;
  std::string error;
  bool loaded = false;
  uint64_t time = 0;
  uint64_t clock_cycles = 0;
  oa_runtime_metrics metrics{};
#if VM_TRACE
  std::unique_ptr<VerilatedVcdC> wave;
#endif
};

namespace {

oa_status fail(oa_model *model, oa_status status, const std::string &message) {
  if (model)
    model->error = message;
  return status;
}

void evaluate(oa_model *model) {
  model->top->eval();
#if VM_TRACE
  if (model->wave)
    model->wave->dump(model->time++);
#endif
}

void tick(oa_model *model) {
  model->top->clk = 1;
  evaluate(model);
  model->top->clk = 0;
  evaluate(model);
  ++model->clock_cycles;
}

uint32_t parameter_stream_word(const std::vector<uint8_t> &blob, size_t offset, size_t word_index,
                               size_t width, unsigned encoding, size_t payload_bytes) {
  size_t byte_offset = offset;
  size_t bytes_per_word = width;
  if (encoding == 2) {
    // Eight consecutive signed-int4 values occupy one 32-bit stream word.
    byte_offset += word_index * 4;
    bytes_per_word = 4;
  } else if (encoding == 3) {
    // One canonical 2:4 group occupies value0, value1 and pattern bytes.
    byte_offset += word_index * 3;
    bytes_per_word = 3;
  } else {
    byte_offset += word_index * width;
  }

  uint32_t value = 0;
  const size_t payload_end = offset + payload_bytes;
  for (size_t byte = 0; byte < bytes_per_word && byte_offset + byte < payload_end; ++byte)
    value |= uint32_t(blob[byte_offset + byte]) << (byte * 8);
  return value;
}

bool send_parameter_tensor(oa_model *model, const std::vector<uint8_t> &blob, uint16_t id,
                           size_t offset, size_t first_word, size_t word_count, size_t width,
                           unsigned encoding, size_t payload_bytes) {
  model->top->param_id = id;
  model->top->param_valid = 1;
  evaluate(model);
  for (size_t index = 0; index < word_count; ++index) {
    model->top->param_data =
        parameter_stream_word(blob, offset, first_word + index, width, encoding, payload_bytes);
    // Parameter stores may decode the ID and bank through combinational
    // request logic. Settle the new payload before it is sampled.
    evaluate(model);
    bool sent = false;
    for (unsigned timeout = 0; timeout < 100000; ++timeout) {
      if (model->top->param_ready) {
        tick(model);
        sent = true;
        break;
      }
      tick(model);
    }
    if (!sent) {
      model->top->param_valid = 0;
      evaluate(model);
      return false;
    }
  }
  model->top->param_valid = 0;
  evaluate(model);
  return true;
}

bool json_string_after(const std::string &text, const std::string &key, size_t start,
                       std::string *value) {
  const std::string token = "\"" + key + "\"";
  size_t position = text.find(token, start);
  if (position == std::string::npos)
    return false;
  position = text.find(':', position + token.size());
  if (position == std::string::npos)
    return false;
  position = text.find('"', position + 1);
  if (position == std::string::npos)
    return false;
  const size_t end = text.find('"', position + 1);
  if (end == std::string::npos)
    return false;
  *value = text.substr(position + 1, end - position - 1);
  return true;
}

} // namespace

extern "C" oa_status oa_model_create(oa_model **result, const char *wave_path) {
  if (!result)
    return OA_INVALID_ARGUMENT;
  *result = nullptr;
  std::unique_ptr<oa_model> model(new oa_model);
  model->top.reset(new VOpenAccelNetwork);
  model->top->clk = 0;
  model->top->reset = 0;
  model->top->enable = 0;
  model->top->param_id = 0;
  model->top->param_data = 0;
  model->top->param_valid = 0;
  model->top->input_data = 0;
  model->top->input_valid = 0;
  model->top->score_ready = 0;
  model->top->class_ready = 0;
#if VM_TRACE
  if (wave_path && wave_path[0]) {
    Verilated::traceEverOn(true);
    model->wave.reset(new VerilatedVcdC);
    model->top->trace(model->wave.get(), 99);
    model->wave->open(wave_path);
  }
#else
  if (wave_path && wave_path[0])
    return fail(model.get(), OA_CONFIG_ERROR, "static library was built without waveform support");
#endif
  evaluate(model.get());
  *result = model.release();
  return OA_OK;
}

extern "C" oa_status oa_model_reset(oa_model *model) {
  if (!model || !model->top)
    return OA_INVALID_ARGUMENT;
  model->top->reset = 1;
  tick(model);
  tick(model);
  model->top->reset = 0;
  model->top->param_valid = 0;
  model->top->input_valid = 0;
  model->top->score_ready = 0;
  model->top->class_ready = 0;
  model->loaded = false;
  model->metrics = {};
  model->error.clear();
  return OA_OK;
}

extern "C" oa_status oa_model_load(oa_model *model, const char *network_path,
                                   const char *parameter_root) {
  if (!model || !network_path || !parameter_root)
    return OA_INVALID_ARGUMENT;
  std::vector<uint8_t> network;
  if (!load_file(network_path, &network, &model->error))
    return OA_IO_ERROR;
  if (digest(network) != OA_NETWORK_FILE_SHA256)
    return fail(model, OA_CONFIG_ERROR,
                "network configuration SHA256 does not match the compiled model");
  std::vector<uint8_t> manifest_bytes;
  if (!load_file(std::string(parameter_root) + "/manifest.json", &manifest_bytes, &model->error))
    return OA_PARAMETER_ERROR;
  const std::string manifest(manifest_bytes.begin(), manifest_bytes.end());
  std::string manifest_network_sha;
  if (!json_string_after(manifest, "network_sha256", 0, &manifest_network_sha) ||
      manifest_network_sha != OA_NETWORK_SHA256)
    return fail(model, OA_PARAMETER_ERROR,
                "parameter manifest was exported for a different network configuration");
  const size_t sha_section = manifest.find("\"sha256\"");
  if (sha_section == std::string::npos)
    return fail(model, OA_PARAMETER_ERROR, "parameter manifest has no sha256 section");
  std::string parameter_sha;
  if (!json_string_after(manifest, "parameters.bin", sha_section, &parameter_sha))
    return fail(model, OA_PARAMETER_ERROR,
                "parameter manifest is missing a runtime artifact SHA256");
  std::vector<uint8_t> blob;
  if (!load_file(std::string(parameter_root) + "/parameters.bin", &blob, &model->error))
    return OA_PARAMETER_ERROR;
  if (digest(blob) != parameter_sha)
    return fail(model, OA_PARAMETER_ERROR, "SHA256 mismatch: parameters.bin");
  oa_model_reset(model);
  const uint64_t parameter_start_cycle = model->clock_cycles;
  // An input presented before every parameter bank is complete must be
  // rejected without consuming or modifying it.
  model->top->enable = 1;
  model->top->input_valid = 1;
  model->top->input_data = 0;
  evaluate(model);
  if (model->top->input_ready) {
    model->top->input_valid = 0;
    evaluate(model);
    return fail(model, OA_CONFIG_ERROR, "network accepted input before parameters were complete");
  }
  model->top->input_valid = 0;
  evaluate(model);
  std::vector<size_t> offsets(OA_PARAM_TENSOR_COUNT);
  size_t blob_end = 0;
  for (size_t id = 0; id < OA_PARAM_TENSOR_COUNT; ++id) {
    blob_end = (blob_end + 3u) & ~size_t(3u);
    offsets[id] = blob_end;
    blob_end += OA_PARAM_BYTES[id];
  }
  if (blob_end > blob.size())
    return fail(model, OA_PARAMETER_ERROR,
                "parameters.bin is shorter than the compiled tensor table");
  for (size_t index = 0; index < blob.size(); ++index) {
    bool payload = false;
    for (size_t id = 0; id < OA_PARAM_TENSOR_COUNT; ++id)
      payload |= index >= offsets[id] && index < offsets[id] + OA_PARAM_BYTES[id];
    if (!payload && blob[index] != 0)
      return fail(model, OA_PARAMETER_ERROR, "parameters.bin has non-zero alignment padding");
  }
  // Send one storage word from every non-empty tensor first to retain coverage
  // of the independent implicit counters and interleaved IDs. Packed int4 and
  // 2:4 tensors remain compressed across the public 32-bit parameter stream.
  for (size_t id = 0; id < OA_PARAM_TENSOR_COUNT; ++id)
    if (OA_PARAM_STREAM_WORDS[id] > 0 &&
        !send_parameter_tensor(model, blob, static_cast<uint16_t>(id), offsets[id], 0, 1,
                               OA_PARAM_WIDTHS[id], OA_PARAM_ENCODINGS[id], OA_PARAM_BYTES[id]))
      return fail(model, OA_TIMEOUT, "parameter tensor timeout");
  for (size_t id = 0; id < OA_PARAM_TENSOR_COUNT; ++id)
    if (OA_PARAM_STREAM_WORDS[id] > 1 &&
        !send_parameter_tensor(model, blob, static_cast<uint16_t>(id), offsets[id], 1,
                               OA_PARAM_STREAM_WORDS[id] - 1, OA_PARAM_WIDTHS[id],
                               OA_PARAM_ENCODINGS[id], OA_PARAM_BYTES[id]))
      return fail(model, OA_TIMEOUT, "parameter tensor timeout");
  // Every tensor is exact-sized and an invalid ID must also be rejected.
  model->top->param_valid = 1;
  model->top->param_data = 0;
  for (size_t id = 0; id <= OA_PARAM_TENSOR_COUNT; ++id) {
    model->top->param_id = id == OA_PARAM_TENSOR_COUNT ? 65535u : id;
    evaluate(model);
    if (model->top->param_ready) {
      model->top->param_valid = 0;
      return fail(model, OA_CONFIG_ERROR, "network accepted an extra parameter");
    }
  }
  model->top->param_valid = 0;
  evaluate(model);
  model->loaded = true;
  model->metrics.parameter_load_cycles = model->clock_cycles - parameter_start_cycle;
  model->error.clear();
  return OA_OK;
}

extern "C" oa_status oa_model_infer(oa_model *model, const int8_t *input, size_t input_count,
                                    int32_t *scores, size_t score_capacity,
                                    uint16_t *predicted_class) {
  if (!model || !input || !scores || !predicted_class)
    return OA_INVALID_ARGUMENT;
  if (!model->loaded)
    return fail(model, OA_PARAMETER_ERROR, "model parameters are not loaded");
  if (input_count != OA_INPUT_COUNT || score_capacity < OA_SCORE_COUNT)
    return fail(model, OA_INVALID_ARGUMENT,
                "input or score buffer size does not match the compiled network");
  const uint64_t inference_start_cycle = model->clock_cycles;
  model->top->enable = 1;
  model->top->input_valid = 1;
  evaluate(model);
  for (size_t index = 0; index < input_count; ++index) {
    model->top->input_data = static_cast<uint8_t>(input[index]);
    // Settle payload-dependent combinational paths before the rising edge.
    // Some backends route a stream write through an explicit bank request;
    // without this evaluation Verilator can sample the previous element even
    // though ready was already high.
    evaluate(model);
    bool sent = false;
    for (unsigned timeout = 0; timeout < 100000; ++timeout) {
      if (model->top->input_ready) {
        tick(model);
        sent = true;
        break;
      }
      tick(model);
    }
    if (!sent) {
      model->top->input_valid = 0;
      return fail(model, OA_TIMEOUT, "input stream timeout");
    }
  }
  model->top->input_valid = 0;
  evaluate(model);
  size_t received = 0;
  bool stalled = false;
  bool score_released = false;
  unsigned score_stall_cycles = 0;
  uint16_t stalled_index = 0;
  int32_t stalled_data = 0;
  model->top->score_ready = 0;
  evaluate(model);
  for (size_t cycle = 0; cycle < OA_INFER_TIMEOUT_CYCLES && received < OA_SCORE_COUNT; ++cycle) {
    if (stalled && (!model->top->score_valid || model->top->score_index != stalled_index ||
                    static_cast<int32_t>(model->top->score_data) != stalled_data))
      return fail(model, OA_CONFIG_ERROR, "score payload changed while backpressured");
    if (model->top->score_valid && !score_released && ++score_stall_cycles == 3) {
      model->top->score_ready = 1;
      evaluate(model);
      score_released = true;
    }
    stalled = model->top->score_valid && !score_released;
    if (stalled) {
      stalled_index = model->top->score_index;
      stalled_data = static_cast<int32_t>(model->top->score_data);
    }
    if (model->top->score_valid && model->top->score_ready) {
      const size_t index = model->top->score_index;
      if (index != received || index >= score_capacity)
        return fail(model, OA_CONFIG_ERROR, "score stream index/order mismatch");
      scores[index] = static_cast<int32_t>(model->top->score_data);
      ++received;
    }
    tick(model);
  }
  model->top->score_ready = 0;
  if (received != OA_SCORE_COUNT)
    return fail(model, OA_TIMEOUT, "score stream timeout");
  model->top->class_ready = 0;
  bool class_stalled = false;
  unsigned class_stall_cycles = 0;
  uint16_t stalled_class = 0;
  evaluate(model);
  for (unsigned timeout = 0; timeout < 10000; ++timeout) {
    if (model->top->class_valid && ++class_stall_cycles == 3) {
      model->top->class_ready = 1;
      evaluate(model);
    }
    if (class_stalled && (!model->top->class_valid || model->top->class_data != stalled_class))
      return fail(model, OA_CONFIG_ERROR, "class payload changed while backpressured");
    class_stalled = model->top->class_valid && !model->top->class_ready;
    if (class_stalled)
      stalled_class = model->top->class_data;
    if (model->top->class_valid && model->top->class_ready) {
      *predicted_class = model->top->class_data;
      tick(model);
      model->top->class_ready = 0;
      model->metrics.last_inference_cycles = model->clock_cycles - inference_start_cycle;
      model->metrics.total_inference_cycles += model->metrics.last_inference_cycles;
      ++model->metrics.completed_inferences;
      model->error.clear();
      return OA_OK;
    }
    tick(model);
  }
  model->top->class_ready = 0;
  return fail(model, OA_TIMEOUT, "class stream timeout");
}

extern "C" void oa_model_destroy(oa_model *model) {
  if (!model)
    return;
  if (model->top)
    model->top->final();
#if VM_TRACE
  if (model->wave)
    model->wave->close();
#endif
  delete model;
}

extern "C" const char *oa_model_error(const oa_model *model) {
  return model ? model->error.c_str() : "invalid model";
}

extern "C" oa_status oa_model_metrics(const oa_model *model, oa_runtime_metrics *metrics) {
  if (!model || !metrics)
    return OA_INVALID_ARGUMENT;
  *metrics = model->metrics;
  return OA_OK;
}

extern "C" size_t oa_model_input_count(void) { return OA_INPUT_COUNT; }
extern "C" size_t oa_model_score_count(void) { return OA_SCORE_COUNT; }
