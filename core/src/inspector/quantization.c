#include "pfcl/quantization.h"

#include <string.h>

static int nominal_bits_from_name(const char * name) {
    static const struct {
        const char * prefix;
        int bits;
    } prefixes[] = {
        {"mxfp4", 4},
        {"nvfp4", 4},
        {"f8_e4m3", 8},
        {"bf16", 16},
        {"f16", 16},
        {"f32", 32},
        {"f64", 64},
        {"i8", 8},
        {"i16", 16},
        {"i32", 32},
        {"i64", 64},
        {"iq1", 1},
        {"q1", 1},
        {"tq1", 1},
        {"iq2", 2},
        {"q2", 2},
        {"tq2", 2},
        {"iq3", 3},
        {"q3", 3},
        {"iq4", 4},
        {"q4", 4},
        {"iq5", 5},
        {"q5", 5},
        {"q6", 6},
        {"q8", 8},
    };

    for (size_t index = 0; index < sizeof(prefixes) / sizeof(prefixes[0]); ++index) {
        const size_t length = strlen(prefixes[index].prefix);
        if (strncmp(name, prefixes[index].prefix, length) == 0) {
            return prefixes[index].bits;
        }
    }
    return 0;
}

struct pfcl_quant_info pfcl_quantization_info(enum ggml_type type) {
    struct pfcl_quant_info info = {0};
    const char * name = ggml_type_name(type);
    const int64_t block_size = ggml_blck_size(type);
    const size_t block_bytes = ggml_type_size(type);

    info.nominal_bits_per_element = name == NULL ? 0 : nominal_bits_from_name(name);
    info.block_size = block_size;
    info.block_bytes = block_bytes;
    info.quantized = ggml_is_quantized(type);
    if (block_size > 0 && block_bytes > 0) {
        info.storage_bits_per_element =
            (double) block_bytes * 8.0 / (double) block_size;
    }
    return info;
}

const char * pfcl_file_type_name(uint64_t file_type) {
    switch (file_type & UINT64_C(0x3ff)) {
        case 0: return "ALL_F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 7: return "Q8_0";
        case 8: return "Q5_0";
        case 9: return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        case 36: return "TQ1_0";
        case 37: return "TQ2_0";
        case 38: return "MXFP4_MOE";
        case 39: return "NVFP4";
        case 40: return "Q1_0";
        case 41: return "Q2_0";
        case 42: return "F8_E4M3";
        default: return NULL;
    }
}
