#ifndef OPENACCEL_RUNTIME_H
#define OPENACCEL_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct oa_model oa_model;

typedef enum oa_status {
  OA_OK = 0,
  OA_INVALID_ARGUMENT = 1,
  OA_IO_ERROR = 2,
  OA_CONFIG_ERROR = 3,
  OA_PARAMETER_ERROR = 4,
  OA_TIMEOUT = 5
} oa_status;

typedef struct oa_runtime_metrics {
  uint64_t parameter_load_cycles;
  uint64_t last_inference_cycles;
  uint64_t total_inference_cycles;
  uint64_t completed_inferences;
} oa_runtime_metrics;

oa_status oa_model_create(oa_model **result, const char *wave_path);
oa_status oa_model_load(oa_model *model, const char *network_path, const char *parameter_root);
oa_status oa_model_reset(oa_model *model);
oa_status oa_model_infer(oa_model *model, const int8_t *input, size_t input_count, int32_t *scores,
                         size_t score_capacity, uint16_t *predicted_class);
void oa_model_destroy(oa_model *model);
const char *oa_model_error(const oa_model *model);
oa_status oa_model_metrics(const oa_model *model, oa_runtime_metrics *metrics);
size_t oa_model_input_count(void);
size_t oa_model_score_count(void);

#ifdef __cplusplus
}
#endif

#endif
