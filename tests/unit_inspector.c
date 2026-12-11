#include "pfcl/inspector.h"
#include "pfcl/quantization.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    uint64_t result = 0;
    assert(pfcl_add_u64(UINT64_MAX - 1, 1, &result));
    assert(result == UINT64_MAX);
    assert(!pfcl_add_u64(UINT64_MAX, 1, &result));
    assert(pfcl_mul_u64(UINT64_MAX, 1, &result));
    assert(result == UINT64_MAX);
    assert(!pfcl_mul_u64(UINT64_MAX, 2, &result));
    assert(!pfcl_mul_u64(1, 2, NULL));

    assert(strcmp(pfcl_template_status(NULL), "unknown") == 0);
    assert(strcmp(pfcl_template_status("plain content"), "not_detected") == 0);
    assert(strcmp(pfcl_template_status("{{ tools }}"), "detected") == 0);
    assert(strcmp(pfcl_template_status("<think>analysis</think>"), "detected") == 0);

    const struct pfcl_quant_info q4 = pfcl_quantization_info(GGML_TYPE_Q4_K);
    assert(q4.nominal_bits_per_element == 4);
    assert(q4.storage_bits_per_element > 4.0);
    assert(pfcl_quantization_info(GGML_TYPE_MXFP4).nominal_bits_per_element == 4);
    assert(pfcl_quantization_info(GGML_TYPE_Q8_0).nominal_bits_per_element == 8);
    assert(pfcl_quantization_info(GGML_TYPE_F32).nominal_bits_per_element == 32);
    assert(strcmp(pfcl_file_type_name(29), "IQ2_M") == 0);
    assert(strcmp(pfcl_file_type_name(38), "MXFP4_MOE") == 0);
    assert(strcmp(pfcl_file_type_name(15), "Q4_K_M") == 0);
    assert(pfcl_file_type_name(999) == NULL);
    return 0;
}
