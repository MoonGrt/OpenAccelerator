#include "openaccel/runtime.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

  struct Options {
    std::string network;
    std::string parameters;
    std::string input;
    std::string output;
    std::string wave;
  };

  bool parse_options(int argc, char **argv, Options *options) {
    for (int index = 1; index < argc; ++index) {
      const std::string option = argv[index];
      if (index + 1 >= argc) return false;
      const std::string value = argv[++index];
      if (option == "--network") options->network = value;
      else if (option == "--params") options->parameters = value;
      else if (option == "--input") options->input = value;
      else if (option == "--output") options->output = value;
      else if (option == "--wave") options->wave = value;
      else return false;
    }
    return !options->network.empty() && !options->parameters.empty() &&
          !options->input.empty() && !options->output.empty();
  }

  bool load_input(const std::string &path, std::vector<int8_t> *contents) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return false;
    const std::streamsize size = input.tellg();
    if (size < 0) return false;
    input.seekg(0);
    contents->resize(static_cast<size_t>(size));
    return size == 0 || static_cast<bool>(input.read(
        reinterpret_cast<char *>(contents->data()), size));
  }

  void write_u16(std::ofstream &output, uint16_t value) {
    const char bytes[2] = {static_cast<char>(value), static_cast<char>(value >> 8)};
    output.write(bytes, sizeof(bytes));
  }

  void write_u32(std::ofstream &output, uint32_t value) {
    const char bytes[4] = {static_cast<char>(value), static_cast<char>(value >> 8),
                          static_cast<char>(value >> 16), static_cast<char>(value >> 24)};
    output.write(bytes, sizeof(bytes));
  }

}  // namespace

int main(int argc, char **argv) {
  Options options;
  if (!parse_options(argc, argv, &options)) {
    std::fprintf(stderr,
        "usage: %s --network FILE --params DIR --input FILE --output FILE [--wave FILE]\n",
        argv[0]);
    return 2;
  }
  std::vector<int8_t> input;
  if (!load_input(options.input, &input)) {
    std::fprintf(stderr, "OpenAccel launch: cannot read %s\n", options.input.c_str());
    return 2;
  }
  const size_t input_count = oa_model_input_count();
  const size_t score_count = oa_model_score_count();
  if (input.empty() || input.size() % input_count != 0) {
    std::fprintf(stderr, "OpenAccel launch: input size must be a non-zero multiple of %zu\n",
                 input_count);
    return 2;
  }
  const size_t samples = input.size() / input_count;
  if (samples > std::numeric_limits<uint32_t>::max() ||
      score_count > std::numeric_limits<uint32_t>::max()) {
    std::fprintf(stderr, "OpenAccel launch: OAO1 dimensions exceed uint32\n");
    return 2;
  }
  oa_model *model = nullptr;
  oa_status status = oa_model_create(&model, options.wave.empty() ? nullptr : options.wave.c_str());
  if (status != OA_OK) {
    std::fprintf(stderr, "OpenAccel launch: model creation failed\n");
    return 2;
  }
  status = oa_model_load(model, options.network.c_str(), options.parameters.c_str());
  if (status != OA_OK) {
    std::fprintf(stderr, "OpenAccel launch: %s\n", oa_model_error(model));
    oa_model_destroy(model);
    return 2;
  }
  std::ofstream output(options.output, std::ios::binary | std::ios::trunc);
  if (!output) {
    std::fprintf(stderr, "OpenAccel launch: cannot write %s\n", options.output.c_str());
    oa_model_destroy(model);
    return 2;
  }
  output.write("OAO1", 4);
  write_u32(output, static_cast<uint32_t>(samples));
  write_u32(output, static_cast<uint32_t>(score_count));
  std::vector<int32_t> scores(score_count);
  for (size_t sample = 0; sample < samples; ++sample) {
    uint16_t predicted = 0;
    status = oa_model_infer(model, input.data() + sample * input_count,
                            input_count, scores.data(), scores.size(), &predicted);
    if (status != OA_OK) {
      std::fprintf(stderr, "OpenAccel launch: sample %zu: %s\n",
                   sample, oa_model_error(model));
      oa_model_destroy(model);
      return 2;
    }
    for (int32_t score : scores) write_u32(output, static_cast<uint32_t>(score));
    write_u16(output, predicted);
    write_u16(output, 0);
    std::printf("sample %zu: class %u\n", sample, unsigned(predicted));
  }
  if (!output) {
    std::fprintf(stderr, "OpenAccel launch: failed while writing %s\n", options.output.c_str());
    oa_model_destroy(model);
    return 2;
  }
  oa_model_destroy(model);
  std::printf("OpenAccel launch: PASS %zu sample(s), %zu score(s) each\n",
              samples, score_count);
  return 0;
}
