#include "pfcl/inspector.h"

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
    return 0;
}
