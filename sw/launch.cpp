#include "openaccel/runtime.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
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
  std::string metrics;
};

using Clock = std::chrono::steady_clock;

double elapsed_seconds(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

bool parse_options(int argc, char **argv, Options *options) {
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (index + 1 >= argc)
      return false;
    const std::string value = argv[++index];
    if (option == "--network")
      options->network = value;
    else if (option == "--params")
      options->parameters = value;
    else if (option == "--input")
      options->input = value;
    else if (option == "--output")
      options->output = value;
    else if (option == "--wave")
      options->wave = value;
    else if (option == "--metrics")
      options->metrics = value;
    else
      return false;
  }
  return !options->network.empty() && !options->parameters.empty() && !options->input.empty() &&
         !options->output.empty();
}

bool load_input(const std::string &path, std::vector<int8_t> *contents) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    return false;
  const std::streamsize size = input.tellg();
  if (size < 0)
    return false;
  input.seekg(0);
  contents->resize(static_cast<size_t>(size));
  return size == 0 ||
         static_cast<bool>(input.read(reinterpret_cast<char *>(contents->data()), size));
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

bool write_metrics(const Options &options, size_t samples, size_t input_count, size_t score_count,
                   double input_seconds, double create_seconds, double parameter_seconds,
                   double inference_seconds, double total_seconds, const oa_runtime_metrics &rtl) {
  if (options.metrics.empty())
    return true;
  std::ofstream output(options.metrics, std::ios::trunc);
  if (!output)
    return false;
  output << std::fixed << std::setprecision(9) << "{\n"
         << "  \"schema_version\": 2,\n"
         << "  \"samples\": " << samples << ",\n"
         << "  \"input_elements\": " << input_count << ",\n"
         << "  \"score_elements\": " << score_count << ",\n"
         << "  \"input_load_seconds\": " << input_seconds << ",\n"
         << "  \"model_create_seconds\": " << create_seconds << ",\n"
         << "  \"parameter_load_seconds\": " << parameter_seconds << ",\n"
         << "  \"inference_seconds\": " << inference_seconds << ",\n"
         << "  \"seconds_per_sample\": " << inference_seconds / static_cast<double>(samples)
         << ",\n"
         << "  \"rtl_cycles\": {\n"
         << "    \"parameter_load\": " << rtl.parameter_load_cycles << ",\n"
         << "    \"last_inference\": " << rtl.last_inference_cycles << ",\n"
         << "    \"total_inference\": " << rtl.total_inference_cycles << ",\n"
         << "    \"completed_inferences\": " << rtl.completed_inferences << "\n"
         << "  },\n"
         << "  \"total_seconds\": " << total_seconds << "\n"
         << "}\n";
  return static_cast<bool>(output);
}

} // namespace

int main(int argc, char **argv) {
  const auto total_start = Clock::now();
  Options options;
  if (!parse_options(argc, argv, &options)) {
    std::fprintf(stderr,
                 "usage: %s --network FILE --params DIR --input FILE --output FILE "
                 "[--wave FILE] [--metrics FILE]\n",
                 argv[0]);
    return 2;
  }
  const auto input_start = Clock::now();
  std::vector<int8_t> input;
  if (!load_input(options.input, &input)) {
    std::fprintf(stderr, "OpenAccel launch: cannot read %s\n", options.input.c_str());
    return 2;
  }
  const auto input_end = Clock::now();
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
  const auto create_start = Clock::now();
  oa_status status = oa_model_create(&model, options.wave.empty() ? nullptr : options.wave.c_str());
  const auto create_end = Clock::now();
  if (status != OA_OK) {
    std::fprintf(stderr, "OpenAccel launch: model creation failed\n");
    return 2;
  }
  const auto parameter_start = Clock::now();
  status = oa_model_load(model, options.network.c_str(), options.parameters.c_str());
  const auto parameter_end = Clock::now();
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
  double inference_seconds = 0.0;
  for (size_t sample = 0; sample < samples; ++sample) {
    uint16_t predicted = 0;
    const auto inference_start = Clock::now();
    status = oa_model_infer(model, input.data() + sample * input_count, input_count, scores.data(),
                            scores.size(), &predicted);
    inference_seconds += elapsed_seconds(inference_start, Clock::now());
    if (status != OA_OK) {
      std::fprintf(stderr, "OpenAccel launch: sample %zu: %s\n", sample, oa_model_error(model));
      oa_model_destroy(model);
      return 2;
    }
    for (int32_t score : scores)
      write_u32(output, static_cast<uint32_t>(score));
    write_u16(output, predicted);
    write_u16(output, 0);
    std::printf("sample %zu: class %u\n", sample, unsigned(predicted));
  }
  if (!output) {
    std::fprintf(stderr, "OpenAccel launch: failed while writing %s\n", options.output.c_str());
    oa_model_destroy(model);
    return 2;
  }
  oa_runtime_metrics rtl_metrics{};
  if (oa_model_metrics(model, &rtl_metrics) != OA_OK) {
    std::fprintf(stderr, "OpenAccel launch: cannot read runtime metrics\n");
    oa_model_destroy(model);
    return 2;
  }
  oa_model_destroy(model);
  const auto total_end = Clock::now();
  if (!write_metrics(options, samples, input_count, score_count,
                     elapsed_seconds(input_start, input_end),
                     elapsed_seconds(create_start, create_end),
                     elapsed_seconds(parameter_start, parameter_end), inference_seconds,
                     elapsed_seconds(total_start, total_end), rtl_metrics)) {
    std::fprintf(stderr, "OpenAccel launch: cannot write metrics %s\n", options.metrics.c_str());
    return 2;
  }
  std::printf("OpenAccel launch: PASS %zu sample(s), %zu score(s) each\n", samples, score_count);
  return 0;
}
