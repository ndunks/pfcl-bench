#ifndef PFCL_QUANTIZATION_H
#define PFCL_QUANTIZATION_H

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

struct pfcl_quant_info {
    int nominal_bits_per_element;
    int64_t block_size;
    size_t block_bytes;
    double storage_bits_per_element;
    bool quantized;
};

struct pfcl_quant_info pfcl_quantization_info(enum ggml_type type);
const char * pfcl_file_type_name(uint64_t file_type);

#endif
