#ifndef ESHKOL_CORE_ONNX_EXPORT_H
#define ESHKOL_CORE_ONNX_EXPORT_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int eshkol_onnx_export(const char* path, const char** names, const int64_t** shapes,
                      const int* ranks, const double** data, const int64_t* counts, int tensors);
#ifdef __cplusplus
}
#endif
#endif
