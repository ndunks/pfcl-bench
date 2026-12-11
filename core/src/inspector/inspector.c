#include "pfcl/inspector.h"

#include "ggml.h"
#include "gguf.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define PFCL_TEXT_CAP (64U * 1024U * 1024U)

bool pfcl_mul_u64(uint64_t left, uint64_t right, uint64_t * result) {
    if (result == NULL || (right != 0 && left > UINT64_MAX / right)) {
        return false;
    }
    *result = left * right;
    return true;
}

bool pfcl_add_u64(uint64_t left, uint64_t right, uint64_t * result) {
    if (result == NULL || right > UINT64_MAX - left) {
        return false;
    }
    *result = left + right;
    return true;
}

const char * pfcl_template_status(const char * text) {
    if (text == NULL) {
        return "unknown";
    }
    if (strstr(text, "tool_calls") != NULL || strstr(text, "tool_call") != NULL ||
        strstr(text, "tools") != NULL || strstr(text, "function_call") != NULL ||
        strstr(text, "<think>") != NULL || strstr(text, "analysis") != NULL ||
        strstr(text, "reasoning_content") != NULL || strstr(text, "final") != NULL) {
        return "detected";
    }
    return "not_detected";
}

static char * pfcl_duplicate_string(const char * value) {
    const size_t length = strlen(value);
    char * copy = malloc(length + 1);
    if (copy != NULL) {
        memcpy(copy, value, length + 1);
    }
    return copy;
}

static bool read_parameter_count(const struct gguf_context * gguf, struct pfcl_report * report) {
    const int64_t key = gguf_find_key(gguf, "general.parameter_count");
    if (key < 0) {
        return true;
    }

    const enum gguf_type type = gguf_get_kv_type(gguf, key);
    switch (type) {
        case GGUF_TYPE_UINT8:
            report->declared_parameters = gguf_get_val_u8(gguf, key);
            break;
        case GGUF_TYPE_UINT16:
            report->declared_parameters = gguf_get_val_u16(gguf, key);
            break;
        case GGUF_TYPE_UINT32:
            report->declared_parameters = gguf_get_val_u32(gguf, key);
            break;
        case GGUF_TYPE_UINT64:
            report->declared_parameters = gguf_get_val_u64(gguf, key);
            break;
        default:
            return true;
    }
    report->declared_parameters_available = true;
    return true;
}

static void calculate_tensors(struct pfcl_report * report) {
    const int64_t count = gguf_get_n_tensors(report->gguf);
    for (int64_t index = 0; index < count; ++index) {
        const int64_t * dimensions = gguf_get_tensor_ne(report->gguf, index);
        uint64_t elements = 1;
        for (int dimension = 0; dimension < GGML_MAX_DIMS; ++dimension) {
            if (dimensions[dimension] < 0 ||
                !pfcl_mul_u64(elements, (uint64_t) dimensions[dimension], &elements)) {
                report->tensor_elements_overflow = true;
                break;
            }
        }
        if (!report->tensor_elements_overflow &&
            !pfcl_add_u64(report->tensor_elements, elements, &report->tensor_elements)) {
            report->tensor_elements_overflow = true;
        }

        const size_t bytes = gguf_get_tensor_size(report->gguf, index);
        if (!pfcl_add_u64(report->tensor_payload_bytes, (uint64_t) bytes,
                          &report->tensor_payload_bytes)) {
            report->tensor_payload_bytes_overflow = true;
        }
    }
}

static bool get_metadata_u64(const struct gguf_context * gguf, const char * key, uint64_t * value) {
    const int64_t id = gguf_find_key(gguf, key);
    if (id < 0) return false;
    switch (gguf_get_kv_type(gguf, id)) {
        case GGUF_TYPE_UINT8: *value = gguf_get_val_u8(gguf, id); return true;
        case GGUF_TYPE_UINT16: *value = gguf_get_val_u16(gguf, id); return true;
        case GGUF_TYPE_UINT32: *value = gguf_get_val_u32(gguf, id); return true;
        case GGUF_TYPE_UINT64: *value = gguf_get_val_u64(gguf, id); return true;
        case GGUF_TYPE_INT8: { const int8_t item = gguf_get_val_i8(gguf, id); if (item >= 0) { *value = (uint64_t) item; return true; } return false; }
        case GGUF_TYPE_INT16: { const int16_t item = gguf_get_val_i16(gguf, id); if (item >= 0) { *value = (uint64_t) item; return true; } return false; }
        case GGUF_TYPE_INT32: { const int32_t item = gguf_get_val_i32(gguf, id); if (item >= 0) { *value = (uint64_t) item; return true; } return false; }
        case GGUF_TYPE_INT64: { const int64_t item = gguf_get_val_i64(gguf, id); if (item >= 0) { *value = (uint64_t) item; return true; } return false; }
        default: return false;
    }
}

static bool get_architecture_u64(const struct gguf_context * gguf, const char * architecture,
                                 const char * suffix, uint64_t * value) {
    const size_t architecture_length = strlen(architecture);
    const size_t suffix_length = strlen(suffix);
    if (architecture_length > SIZE_MAX - suffix_length - 2) return false;
    char * key = malloc(architecture_length + suffix_length + 2);
    if (key == NULL) return false;
    memcpy(key, architecture, architecture_length);
    key[architecture_length] = '.';
    memcpy(key + architecture_length + 1, suffix, suffix_length + 1);
    const bool result = get_metadata_u64(gguf, key, value);
    free(key);
    return result;
}

static bool calculate_kv_cache(struct pfcl_report * report) {
    const int64_t architecture_id = gguf_find_key(report->gguf, "general.architecture");
    if (architecture_id < 0 || gguf_get_kv_type(report->gguf, architecture_id) != GGUF_TYPE_STRING) {
        return true;
    }
    const char * architecture = gguf_get_val_str(report->gguf, architecture_id);
    uint64_t layers;
    uint64_t heads_kv;
    uint64_t heads;
    uint64_t embedding_length;
    uint64_t key_length;
    uint64_t value_length;
    uint64_t context_length;
    if (!get_architecture_u64(report->gguf, architecture, "block_count", &layers) || layers == 0 ||
        !get_architecture_u64(report->gguf, architecture, "attention.head_count_kv", &heads_kv) ||
        !get_architecture_u64(report->gguf, architecture, "context_length", &context_length) ||
        context_length == 0) {
        return true;
    }
    if (!get_architecture_u64(report->gguf, architecture, "attention.key_length", &key_length)) {
        if (!get_architecture_u64(report->gguf, architecture, "embedding_length", &embedding_length) ||
            !get_architecture_u64(report->gguf, architecture, "attention.head_count", &heads) ||
            heads == 0 || embedding_length % heads != 0) return true;
        key_length = embedding_length / heads;
    }
    if (!get_architecture_u64(report->gguf, architecture, "attention.value_length", &value_length)) {
        value_length = key_length;
    }
    if (heads_kv == 0) return true;

    uint64_t dimensions_per_head;
    uint64_t dimensions_per_token;
    uint64_t bytes_per_token;
    if (!pfcl_add_u64(key_length, value_length, &dimensions_per_head) ||
        !pfcl_mul_u64(heads_kv, dimensions_per_head, &dimensions_per_token) ||
        !pfcl_mul_u64(dimensions_per_token, 2, &bytes_per_token) ||
        !pfcl_mul_u64(bytes_per_token, layers, &bytes_per_token)) return true;
    const uint64_t default_context = context_length < 512 ? context_length : 512;
    if (!pfcl_mul_u64(bytes_per_token, default_context, &report->kv_cache_default_bytes) ||
        !pfcl_mul_u64(bytes_per_token, context_length, &report->kv_cache_model_context_bytes)) return true;
    report->model_context_tokens = context_length;
    report->kv_cache_estimate_available = true;
    return true;
}

static void check_payload_extent(struct pfcl_report * report) {
    const size_t offset = gguf_get_data_offset(report->gguf);
    const size_t alignment = gguf_get_alignment(report->gguf);
    uint64_t expected_end = offset;
    const int64_t count = gguf_get_n_tensors(report->gguf);

    if (count == 0) {
        report->payload_complete = true;
        return;
    }
    if (alignment == 0 || alignment > UINT64_MAX) {
        return;
    }
    for (int64_t index = 0; index < count; ++index) {
        const uint64_t size = (uint64_t) gguf_get_tensor_size(report->gguf, index);
        uint64_t padded;
        if (!pfcl_add_u64(size, alignment - 1, &padded)) {
            return;
        }
        padded = padded / alignment * alignment;
        if (!pfcl_add_u64(expected_end, padded, &expected_end)) {
            return;
        }
    }
    report->payload_complete = report->file_size >= expected_end;
}

int pfcl_inspect_file(const struct pfcl_options * options, struct pfcl_report * report) {
    if (options == NULL || report == NULL || options->model_path == NULL) {
        return PFCL_EXIT_INTERNAL;
    }

    struct stat file_stat;
    if (stat(options->model_path, &file_stat) != 0) {
        fprintf(stderr, "pfcl-inspect: cannot access '%s': %s\n", options->model_path,
                strerror(errno));
        return PFCL_EXIT_FILE;
    }
    if (!S_ISREG(file_stat.st_mode)) {
        fprintf(stderr, "pfcl-inspect: '%s' is not a regular file\n", options->model_path);
        return PFCL_EXIT_FILE;
    }
    if (file_stat.st_size < 0) {
        fprintf(stderr, "pfcl-inspect: invalid file size for '%s'\n", options->model_path);
        return PFCL_EXIT_FILE;
    }

    report->path = pfcl_duplicate_string(options->model_path);
    if (report->path == NULL) {
        fprintf(stderr, "pfcl-inspect: out of memory while storing file path\n");
        return PFCL_EXIT_INTERNAL;
    }
    const char * slash = strrchr(report->path, '/');
    report->filename = pfcl_duplicate_string(slash == NULL ? report->path : slash + 1);
    if (report->filename == NULL) {
        fprintf(stderr, "pfcl-inspect: out of memory while storing file name\n");
        pfcl_report_destroy(report);
        return PFCL_EXIT_INTERNAL;
    }

    report->options = *options;
    report->file_size = (uint64_t) file_stat.st_size;
    report->modified_time = (int64_t) file_stat.st_mtime;
    report->modified_time_available = true;

    const struct gguf_init_params params = {
        .no_alloc = true,
        .ctx = NULL
    };
    report->gguf = gguf_init_from_file(options->model_path, params);
    if (report->gguf == NULL) {
        fprintf(stderr, "pfcl-inspect: '%s' is not a readable, valid GGUF file\n",
                options->model_path);
        pfcl_report_destroy(report);
        return PFCL_EXIT_MALFORMED;
    }
    if (gguf_get_version(report->gguf) > GGUF_VERSION) {
        fprintf(stderr, "pfcl-inspect: unsupported GGUF version %u\n",
                gguf_get_version(report->gguf));
        pfcl_report_destroy(report);
        return PFCL_EXIT_UNSUPPORTED;
    }

    calculate_tensors(report);
    read_parameter_count(report->gguf, report);
    calculate_kv_cache(report);
    check_payload_extent(report);
    return PFCL_EXIT_SUCCESS;
}

void pfcl_report_destroy(struct pfcl_report * report) {
    if (report == NULL) {
        return;
    }
    gguf_free(report->gguf);
    free(report->path);
    free(report->filename);
    memset(report, 0, sizeof(*report));
}

int pfcl_write_report(FILE * stream, const struct pfcl_report * report) {
    if (report->options.format == PFCL_FORMAT_JSON) {
        return pfcl_write_json(stream, report);
    }
    return pfcl_write_pretty(stream, report);
}
