#include "pfcl/inspector.h"
#include "pfcl/quantization.h"

#include "ggml.h"
#include "gguf.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define PFCL_INDENT "  "

static int newline(FILE * stream, unsigned level) {
    if (fputc('\n', stream) == EOF) {
        return -1;
    }
    for (unsigned index = 0; index < level; ++index) {
        if (fputs(PFCL_INDENT, stream) == EOF) {
            return -1;
        }
    }
    return 0;
}

static int json_string(FILE * stream, const char * value) {
    if (value == NULL) {
        return fputs("null", stream) == EOF ? -1 : 0;
    }
    if (fputc('"', stream) == EOF) {
        return -1;
    }
    const unsigned char * cursor = (const unsigned char *) value;
    const unsigned char * end = cursor + strlen(value);
    while (cursor < end) {
        const unsigned char byte = *cursor;
        const size_t remaining = (size_t) (end - cursor);
        size_t utf8_length = 1;
        bool valid_utf8 = true;
        if (byte >= 0xc2 && byte <= 0xdf) {
            utf8_length = 2;
            valid_utf8 = remaining >= 2 && cursor[1] >= 0x80 && cursor[1] <= 0xbf;
        } else if (byte >= 0xe0 && byte <= 0xef) {
            utf8_length = 3;
            valid_utf8 = remaining >= 3 && cursor[1] >= 0x80 && cursor[1] <= 0xbf &&
                          cursor[2] >= 0x80 && cursor[2] <= 0xbf &&
                          !(byte == 0xe0 && cursor[1] < 0xa0) &&
                          !(byte == 0xed && cursor[1] >= 0xa0);
        } else if (byte >= 0xf0 && byte <= 0xf4) {
            utf8_length = 4;
            valid_utf8 = remaining >= 4 && cursor[1] >= 0x80 && cursor[1] <= 0xbf &&
                          cursor[2] >= 0x80 && cursor[2] <= 0xbf &&
                          cursor[3] >= 0x80 && cursor[3] <= 0xbf &&
                          !(byte == 0xf0 && cursor[1] < 0x90) &&
                          !(byte == 0xf4 && cursor[1] >= 0x90);
        } else if (byte >= 0x80) {
            valid_utf8 = false;
        }
        if (utf8_length > 1 && valid_utf8) {
            if (fwrite(cursor, 1, utf8_length, stream) != utf8_length) return -1;
            cursor += utf8_length;
            continue;
        }
        if (!valid_utf8) {
            if (fprintf(stream, "\\u%04x", (unsigned) byte) < 0) return -1;
            ++cursor;
            continue;
        }
        switch (byte) {
            case '"': if (fputs("\\\"", stream) == EOF) return -1; break;
            case '\\': if (fputs("\\\\", stream) == EOF) return -1; break;
            case '\b': if (fputs("\\b", stream) == EOF) return -1; break;
            case '\f': if (fputs("\\f", stream) == EOF) return -1; break;
            case '\n': if (fputs("\\n", stream) == EOF) return -1; break;
            case '\r': if (fputs("\\r", stream) == EOF) return -1; break;
            case '\t': if (fputs("\\t", stream) == EOF) return -1; break;
            default:
                if (byte < 0x20) {
                    if (fprintf(stream, "\\u%04x", (unsigned) byte) < 0) return -1;
                } else if (fputc((int) byte, stream) == EOF) {
                    return -1;
                }
                break;
        }
        ++cursor;
    }
    return fputc('"', stream) == EOF ? -1 : 0;
}

static int json_key(FILE * stream, const char * key) {
    if (json_string(stream, key) != 0 || fputs(": ", stream) == EOF) {
        return -1;
    }
    return 0;
}

static int json_bool(FILE * stream, bool value) {
    return fputs(value ? "true" : "false", stream) == EOF ? -1 : 0;
}

static int json_number_u64(FILE * stream, uint64_t value) {
    return fprintf(stream, "%" PRIu64, value) < 0 ? -1 : 0;
}

static int json_i64(FILE * stream, int64_t value) {
    return fprintf(stream, "%" PRId64, value) < 0 ? -1 : 0;
}

static bool key_has_prefix(const char * key, const char * prefix) {
    const size_t length = strlen(prefix);
    return strncmp(key, prefix, length) == 0;
}

static int json_scalar(FILE * stream, const struct gguf_context * gguf, int64_t id,
                       enum gguf_type type) {
    switch (type) {
        case GGUF_TYPE_UINT8: return json_number_u64(stream, gguf_get_val_u8(gguf, id));
        case GGUF_TYPE_INT8: return json_i64(stream, gguf_get_val_i8(gguf, id));
        case GGUF_TYPE_UINT16: return json_number_u64(stream, gguf_get_val_u16(gguf, id));
        case GGUF_TYPE_INT16: return json_i64(stream, gguf_get_val_i16(gguf, id));
        case GGUF_TYPE_UINT32: return json_number_u64(stream, gguf_get_val_u32(gguf, id));
        case GGUF_TYPE_INT32: return json_i64(stream, gguf_get_val_i32(gguf, id));
        case GGUF_TYPE_FLOAT32: {
            const double value = (double) gguf_get_val_f32(gguf, id);
            return isfinite(value) ? (fprintf(stream, "%.9g", value) < 0 ? -1 : 0) :
                                     (fputs("null", stream) == EOF ? -1 : 0);
        }
        case GGUF_TYPE_BOOL: return json_bool(stream, gguf_get_val_bool(gguf, id));
        case GGUF_TYPE_STRING: return json_string(stream, gguf_get_val_str(gguf, id));
        case GGUF_TYPE_UINT64: return json_number_u64(stream, gguf_get_val_u64(gguf, id));
        case GGUF_TYPE_INT64: return json_i64(stream, gguf_get_val_i64(gguf, id));
        case GGUF_TYPE_FLOAT64: {
            const double value = gguf_get_val_f64(gguf, id);
            return isfinite(value) ? (fprintf(stream, "%.17g", value) < 0 ? -1 : 0) :
                                     (fputs("null", stream) == EOF ? -1 : 0);
        }
        case GGUF_TYPE_ARRAY:
        case GGUF_TYPE_COUNT: return fputs("null", stream) == EOF ? -1 : 0;
    }
    return -1;
}

static int json_array_element(FILE * stream, const struct gguf_context * gguf, int64_t id,
                              enum gguf_type type, const void * data, size_t index) {
    if (type == GGUF_TYPE_STRING) {
        return json_string(stream, gguf_get_arr_str(gguf, id, index));
    }
    union {
        uint8_t u8;
        int8_t i8;
        uint16_t u16;
        int16_t i16;
        uint32_t u32;
        int32_t i32;
        float f32;
        uint64_t u64;
        int64_t i64;
        double f64;
    } value;
    switch (type) {
        case GGUF_TYPE_UINT8: memcpy(&value.u8, (const uint8_t *) data + index, sizeof(value.u8)); return json_number_u64(stream, value.u8);
        case GGUF_TYPE_INT8: memcpy(&value.i8, (const int8_t *) data + index, sizeof(value.i8)); return json_i64(stream, value.i8);
        case GGUF_TYPE_UINT16: memcpy(&value.u16, (const uint16_t *) data + index, sizeof(value.u16)); return json_number_u64(stream, value.u16);
        case GGUF_TYPE_INT16: memcpy(&value.i16, (const int16_t *) data + index, sizeof(value.i16)); return json_i64(stream, value.i16);
        case GGUF_TYPE_UINT32: memcpy(&value.u32, (const uint32_t *) data + index, sizeof(value.u32)); return json_number_u64(stream, value.u32);
        case GGUF_TYPE_INT32: memcpy(&value.i32, (const int32_t *) data + index, sizeof(value.i32)); return json_i64(stream, value.i32);
        case GGUF_TYPE_FLOAT32: memcpy(&value.f32, (const float *) data + index, sizeof(value.f32)); return isfinite(value.f32) ? (fprintf(stream, "%.9g", (double) value.f32) < 0 ? -1 : 0) : (fputs("null", stream) == EOF ? -1 : 0);
        case GGUF_TYPE_BOOL: memcpy(&value.i8, (const int8_t *) data + index, sizeof(value.i8)); return json_bool(stream, value.i8 != 0);
        case GGUF_TYPE_UINT64: memcpy(&value.u64, (const uint64_t *) data + index, sizeof(value.u64)); return json_number_u64(stream, value.u64);
        case GGUF_TYPE_INT64: memcpy(&value.i64, (const int64_t *) data + index, sizeof(value.i64)); return json_i64(stream, value.i64);
        case GGUF_TYPE_FLOAT64: memcpy(&value.f64, (const double *) data + index, sizeof(value.f64)); return isfinite(value.f64) ? (fprintf(stream, "%.17g", value.f64) < 0 ? -1 : 0) : (fputs("null", stream) == EOF ? -1 : 0);
        case GGUF_TYPE_STRING:
        case GGUF_TYPE_ARRAY:
        case GGUF_TYPE_COUNT: return fputs("null", stream) == EOF ? -1 : 0;
    }
    return -1;
}

static bool omit_value(const struct pfcl_report * report, const char * key) {
    if (!report->options.tokenizer &&
        (strcmp(key, "tokenizer.ggml.tokens") == 0 || strcmp(key, "tokenizer.ggml.scores") == 0 ||
         strcmp(key, "tokenizer.ggml.token_type") == 0 || strcmp(key, "tokenizer.ggml.merges") == 0)) {
        return true;
    }
    if (!report->options.chat_template && strstr(key, "chat_template") != NULL) {
        return true;
    }
    return false;
}

static int json_metadata_value(FILE * stream, const struct pfcl_report * report, int64_t id,
                               unsigned level) {
    const enum gguf_type type = gguf_get_kv_type(report->gguf, id);
    if (type != GGUF_TYPE_ARRAY) {
        return json_scalar(stream, report->gguf, id, type);
    }
    const enum gguf_type element_type = gguf_get_arr_type(report->gguf, id);
    const size_t count = gguf_get_arr_n(report->gguf, id);
    const void * data = element_type == GGUF_TYPE_STRING ? NULL :
                        gguf_get_arr_data(report->gguf, id);
    if (fputc('[', stream) == EOF) return -1;
    for (size_t index = 0; index < count; ++index) {
        if (index != 0 && fputs(", ", stream) == EOF) return -1;
        if (json_array_element(stream, report->gguf, id, element_type, data, index) != 0) return -1;
    }
    (void) level;
    return fputc(']', stream) == EOF ? -1 : 0;
}

static int json_metadata_entry(FILE * stream, const struct pfcl_report * report, int64_t id,
                               unsigned level) {
    const char * key = gguf_get_key(report->gguf, id);
    const enum gguf_type type = gguf_get_kv_type(report->gguf, id);
    const bool omitted = omit_value(report, key);
    if (fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "key") != 0 || json_string(stream, key) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "type") != 0 || json_string(stream, gguf_type_name(type)) != 0) return -1;
    if (type == GGUF_TYPE_ARRAY) {
        const enum gguf_type element_type = gguf_get_arr_type(report->gguf, id);
        if (fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
            json_key(stream, "element_type") != 0 || json_string(stream, gguf_type_name(element_type)) != 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
            json_key(stream, "length") != 0 || fprintf(stream, "%zu", gguf_get_arr_n(report->gguf, id)) < 0) return -1;
    }
    if (fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "value_omitted") != 0 || json_bool(stream, omitted) != 0) return -1;
    if (!omitted) {
        if (fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
            json_key(stream, "value") != 0 || json_metadata_value(stream, report, id, level + 1) != 0) return -1;
    } else {
        if (fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
            json_key(stream, "omission_reason") != 0 ||
            json_string(stream, strstr(key, "chat_template") != NULL ?
                        "use --template to include content" : "use --tokenizer to include large arrays") != 0) return -1;
    }
    if (newline(stream, level) != 0 || fputc('}', stream) == EOF) return -1;
    return 0;
}

static int64_t find_key(const struct gguf_context * gguf, const char * key) {
    return gguf_find_key(gguf, key);
}

static bool has_chat_template(const struct gguf_context * gguf) {
    for (int64_t id = 0; id < gguf_get_n_kv(gguf); ++id) {
        if (strstr(gguf_get_key(gguf, id), "chat_template") == NULL) continue;
        const enum gguf_type type = gguf_get_kv_type(gguf, id);
        if (type == GGUF_TYPE_STRING ||
            (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(gguf, id) == GGUF_TYPE_STRING &&
             gguf_get_arr_n(gguf, id) != 0)) return true;
    }
    return false;
}

static int json_numeric_key(FILE * stream, const struct gguf_context * gguf, const char * key) {
    const int64_t id = find_key(gguf, key);
    if (id < 0) return fputs("null", stream) == EOF ? -1 : 0;
    const enum gguf_type type = gguf_get_kv_type(gguf, id);
    if (type == GGUF_TYPE_UINT8 || type == GGUF_TYPE_UINT16 || type == GGUF_TYPE_UINT32 ||
        type == GGUF_TYPE_UINT64 || type == GGUF_TYPE_INT8 || type == GGUF_TYPE_INT16 ||
        type == GGUF_TYPE_INT32 || type == GGUF_TYPE_INT64) {
        return json_scalar(stream, gguf, id, type);
    }
    return fputs("null", stream) == EOF ? -1 : 0;
}

static int json_string_key(FILE * stream, const struct gguf_context * gguf, const char * key) {
    const int64_t id = find_key(gguf, key);
    return json_string(stream, id >= 0 && gguf_get_kv_type(gguf, id) == GGUF_TYPE_STRING ?
                       gguf_get_val_str(gguf, id) : NULL);
}

static int json_model_object(FILE * stream, const struct pfcl_report * report, unsigned level) {
    bool first = true;
    if (fputc('{', stream) == EOF) return -1;
    for (int64_t id = 0; id < gguf_get_n_kv(report->gguf); ++id) {
        const char * key = gguf_get_key(report->gguf, id);
        if (!key_has_prefix(key, "general.")) continue;
        if (fputs(first ? "" : ",", stream) == EOF || newline(stream, level + 1) != 0 ||
            json_key(stream, key + 8) != 0 || json_metadata_value(stream, report, id, level + 1) != 0) return -1;
        first = false;
    }
    if (!first && newline(stream, level) != 0) return -1;
    return fputc('}', stream) == EOF ? -1 : 0;
}

static const char * get_architecture(const struct gguf_context * gguf) {
    const int64_t id = gguf_find_key(gguf, "general.architecture");
    return id >= 0 && gguf_get_kv_type(gguf, id) == GGUF_TYPE_STRING ?
           gguf_get_val_str(gguf, id) : NULL;
}

static int json_architecture(FILE * stream, const struct pfcl_report * report, unsigned level) {
    const char * architecture = get_architecture(report->gguf);
    if (fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "name") != 0 || json_string(stream, architecture) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "configuration") != 0 || fputc('{', stream) == EOF) return -1;
    bool first = true;
    if (architecture != NULL) {
        for (int64_t id = 0; id < gguf_get_n_kv(report->gguf); ++id) {
            const char * key = gguf_get_key(report->gguf, id);
            const size_t prefix_length = strlen(architecture);
            if (strncmp(key, architecture, prefix_length) != 0 || key[prefix_length] != '.') continue;
            if (fputs(first ? "" : ",", stream) == EOF || newline(stream, level + 2) != 0 ||
                json_key(stream, key + prefix_length + 1) != 0 ||
                json_metadata_value(stream, report, id, level + 2) != 0) return -1;
            first = false;
        }
    }
    if (!first && newline(stream, level + 1) != 0) return -1;
    if (fputc('}', stream) == EOF || newline(stream, level) != 0 || fputc('}', stream) == EOF) return -1;
    return 0;
}

static const char * tensor_role(const char * name) {
    if (strstr(name, "token_embd") != NULL) return "token_embeddings";
    if (strstr(name, "output.weight") != NULL) return "output_projection";
    if (strstr(name, "attn_q") != NULL) return "attention_query";
    if (strstr(name, "attn_k") != NULL) return "attention_key";
    if (strstr(name, "attn_v") != NULL) return "attention_value";
    if (strstr(name, "attn_output") != NULL) return "attention_output";
    if (strstr(name, "ffn") != NULL && strstr(name, "expert") != NULL) return "expert_feed_forward";
    if (strstr(name, "ffn") != NULL) return "feed_forward";
    if (strstr(name, "norm") != NULL) return "normalization";
    return NULL;
}

static int json_tensor_list(FILE * stream, const struct pfcl_report * report, unsigned level) {
    const int64_t count = gguf_get_n_tensors(report->gguf);
    if (fputc('[', stream) == EOF) return -1;
    if (report->options.tensors) {
        for (int64_t index = 0; index < count; ++index) {
            const int64_t * dimensions = gguf_get_tensor_ne(report->gguf, index);
            int dimensions_count = GGML_MAX_DIMS;
            while (dimensions_count > 1 && dimensions[dimensions_count - 1] == 1) dimensions_count--;
            uint64_t elements = 1;
            bool overflow = false;
            for (int dimension = 0; dimension < GGML_MAX_DIMS; ++dimension) {
                if (dimensions[dimension] < 0 || !pfcl_mul_u64(elements, (uint64_t) dimensions[dimension], &elements)) {
                    overflow = true;
                    break;
                }
            }
            if (index != 0 && fputc(',', stream) == EOF) return -1;
            if (newline(stream, level + 1) != 0 || fputc('{', stream) == EOF || newline(stream, level + 2) != 0 ||
                json_key(stream, "name") != 0 || json_string(stream, gguf_get_tensor_name(report->gguf, index)) != 0 ||
                fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
                json_key(stream, "type") != 0 || json_string(stream, ggml_type_name(gguf_get_tensor_type(report->gguf, index))) != 0 ||
                fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
                json_key(stream, "dimensions") != 0 || fputc('[', stream) == EOF) return -1;
            for (int dimension = 0; dimension < dimensions_count; ++dimension) {
                if (dimension != 0 && fputs(", ", stream) == EOF) return -1;
                if (json_i64(stream, dimensions[dimension]) != 0) return -1;
            }
            if (fputs("],", stream) == EOF || newline(stream, level + 2) != 0 ||
                json_key(stream, "element_count") != 0) return -1;
            const int element_write = overflow ?
                (fputs("null", stream) == EOF ? -1 : 0) : json_number_u64(stream, elements);
            if (element_write != 0 ||
                fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
                json_key(stream, "storage_bytes") != 0 ||
                fprintf(stream, "%zu", gguf_get_tensor_size(report->gguf, index)) < 0 ||
                fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
                json_key(stream, "role_heuristic") != 0 || json_string(stream, tensor_role(gguf_get_tensor_name(report->gguf, index))) != 0 ||
                newline(stream, level + 1) != 0 || fputc('}', stream) == EOF) return -1;
        }
        if (count > 0 && newline(stream, level) != 0) return -1;
    }
    return fputc(']', stream) == EOF ? -1 : 0;
}

static bool get_file_type(const struct pfcl_report * report, uint64_t * value) {
    const int64_t id = find_key(report->gguf, "general.file_type");
    if (id < 0) return false;
    switch (gguf_get_kv_type(report->gguf, id)) {
        case GGUF_TYPE_UINT8: *value = gguf_get_val_u8(report->gguf, id); return true;
        case GGUF_TYPE_UINT16: *value = gguf_get_val_u16(report->gguf, id); return true;
        case GGUF_TYPE_UINT32: *value = gguf_get_val_u32(report->gguf, id); return true;
        case GGUF_TYPE_UINT64: *value = gguf_get_val_u64(report->gguf, id); return true;
        case GGUF_TYPE_INT8: { const int8_t item = gguf_get_val_i8(report->gguf, id); if (item < 0) return false; *value = (uint64_t) item; return true; }
        case GGUF_TYPE_INT16: { const int16_t item = gguf_get_val_i16(report->gguf, id); if (item < 0) return false; *value = (uint64_t) item; return true; }
        case GGUF_TYPE_INT32: { const int32_t item = gguf_get_val_i32(report->gguf, id); if (item < 0) return false; *value = (uint64_t) item; return true; }
        case GGUF_TYPE_INT64: { const int64_t item = gguf_get_val_i64(report->gguf, id); if (item < 0) return false; *value = (uint64_t) item; return true; }
        default: return false;
    }
}

static int json_quantization(FILE * stream, const struct pfcl_report * report, unsigned level) {
    uint64_t counts[GGML_TYPE_COUNT] = {0};
    uint64_t elements[GGML_TYPE_COUNT] = {0};
    uint64_t bytes[GGML_TYPE_COUNT] = {0};
    uint64_t quantized_count = 0;
    uint64_t unquantized_count = 0;
    const int64_t count = gguf_get_n_tensors(report->gguf);
    for (int64_t index = 0; index < count; ++index) {
        const enum ggml_type type = gguf_get_tensor_type(report->gguf, index);
        counts[type]++;
        if (ggml_is_quantized(type)) quantized_count++; else unquantized_count++;
        const int64_t * dimensions = gguf_get_tensor_ne(report->gguf, index);
        uint64_t element_count = 1;
        bool valid = true;
        for (int dimension = 0; dimension < GGML_MAX_DIMS; ++dimension) {
            if (dimensions[dimension] < 0 || !pfcl_mul_u64(element_count, (uint64_t) dimensions[dimension], &element_count)) {
                valid = false;
                break;
            }
        }
        if (valid && !pfcl_add_u64(elements[type], element_count, &elements[type])) elements[type] = UINT64_MAX;
        if (!pfcl_add_u64(bytes[type], (uint64_t) gguf_get_tensor_size(report->gguf, index), &bytes[type])) bytes[type] = UINT64_MAX;
    }
    uint64_t file_type = 0;
    const bool file_type_available = get_file_type(report, &file_type);
    if (fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "file_type") != 0 || json_numeric_key(stream, report->gguf, "general.file_type") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "file_type_name") != 0 ||
        json_string(stream, file_type_available ? pfcl_file_type_name(file_type) : NULL) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "quantization_version") != 0 || json_numeric_key(stream, report->gguf, "general.quantization_version") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "quantized_tensor_count") != 0 || json_number_u64(stream, quantized_count) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "non_quantized_tensor_count") != 0 || json_number_u64(stream, unquantized_count) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "payload_bytes_without_padding") != 0) return -1;
    if (report->tensor_payload_bytes_overflow) {
        if (fputs("null", stream) == EOF) return -1;
    } else if (json_number_u64(stream, report->tensor_payload_bytes) != 0) return -1;
    if (fputs(",", stream) == EOF || newline(stream, level + 1) != 0 || json_key(stream, "types") != 0 ||
        fputc('[', stream) == EOF) return -1;
    bool first = true;
    for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
        if (counts[type] == 0) continue;
        const struct pfcl_quant_info quant = pfcl_quantization_info((enum ggml_type) type);
        if (fputs(first ? "" : ",", stream) == EOF || newline(stream, level + 2) != 0 ||
            fputc('{', stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "name") != 0 || json_string(stream, ggml_type_name((enum ggml_type) type)) != 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "nominal_bits_per_element") != 0 ||
            fprintf(stream, "%d", quant.nominal_bits_per_element) < 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "storage_bits_per_element") != 0 ||
            fprintf(stream, "%.6g", quant.storage_bits_per_element) < 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "block_size") != 0 || json_i64(stream, quant.block_size) != 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "block_bytes") != 0 || fprintf(stream, "%zu", quant.block_bytes) < 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "tensor_count") != 0 || json_number_u64(stream, counts[type]) != 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "element_count") != 0 || json_number_u64(stream, elements[type]) != 0 ||
            fputs(",", stream) == EOF || newline(stream, level + 3) != 0 ||
            json_key(stream, "storage_bytes") != 0 || json_number_u64(stream, bytes[type]) != 0 ||
            newline(stream, level + 2) != 0 || fputc('}', stream) == EOF) return -1;
        first = false;
    }
    if (!first && newline(stream, level + 1) != 0) return -1;
    if (fputs("]", stream) == EOF || newline(stream, level) != 0 || fputc('}', stream) == EOF) return -1;
    return 0;
}

static int json_memory_estimate(FILE * stream, const struct pfcl_report * report, unsigned level) {
    const bool split_file = find_key(report->gguf, "split.no") >= 0 ||
                            find_key(report->gguf, "split.count") >= 0;
    uint64_t combined = 0;
    const bool combined_available = !report->tensor_payload_bytes_overflow &&
        report->kv_cache_estimate_available &&
        pfcl_add_u64(report->tensor_payload_bytes, report->kv_cache_default_bytes, &combined);
    if (fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "basis") != 0 || json_string(stream, "tensor_descriptors_plus_default_f16_kv_cache") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "weight_storage_bytes") != 0 ||
        (report->tensor_payload_bytes_overflow ? (fputs("null", stream) == EOF ? -1 : 0) :
         json_number_u64(stream, report->tensor_payload_bytes)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "weight_coverage") != 0 ||
        json_string(stream, split_file ? "current_split_shard_only" : "single_file") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "kv_cache") != 0 || fputc('{', stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "method") != 0 || json_string(stream, "dense_f16_upper_bound") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "key_type") != 0 || json_string(stream, "f16") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "value_type") != 0 || json_string(stream, "f16") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "default_context_tokens") != 0 ||
        (report->kv_cache_estimate_available ? json_number_u64(stream,
            report->model_context_tokens < 512 ? report->model_context_tokens : 512) :
         (fputs("null", stream) == EOF ? -1 : 0)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "default_bytes") != 0 ||
        (report->kv_cache_estimate_available ? json_number_u64(stream, report->kv_cache_default_bytes) :
         (fputs("null", stream) == EOF ? -1 : 0)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "model_context_tokens") != 0 ||
        (report->kv_cache_estimate_available ? json_number_u64(stream, report->model_context_tokens) :
         (fputs("null", stream) == EOF ? -1 : 0)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "model_context_bytes") != 0 ||
        (report->kv_cache_estimate_available ? json_number_u64(stream, report->kv_cache_model_context_bytes) :
         (fputs("null", stream) == EOF ? -1 : 0)) != 0 || newline(stream, level + 1) != 0 ||
        fputc('}', stream) == EOF || fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "weights_plus_default_kv_bytes") != 0 ||
        (combined_available ? json_number_u64(stream, combined) : (fputs("null", stream) == EOF ? -1 : 0)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "fully_offloaded_device_bytes") != 0 ||
        (combined_available ? json_number_u64(stream, combined) : (fputs("null", stream) == EOF ? -1 : 0)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "runtime_overhead_included") != 0 || json_bool(stream, false) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "offload_aware") != 0 || json_bool(stream, false) != 0 || newline(stream, level) != 0 ||
        fputc('}', stream) == EOF) return -1;
    return 0;
}

static int json_tokenizer(FILE * stream, const struct pfcl_report * report, unsigned level) {
    const int64_t tokens = find_key(report->gguf, "tokenizer.ggml.tokens");
    const int64_t token_types = find_key(report->gguf, "tokenizer.ggml.token_type");
    if (fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "model") != 0 || json_string_key(stream, report->gguf, "tokenizer.ggml.model") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "pre") != 0 || json_string_key(stream, report->gguf, "tokenizer.ggml.pre") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "vocabulary_size") != 0 ||
        (tokens >= 0 && gguf_get_kv_type(report->gguf, tokens) == GGUF_TYPE_ARRAY ?
         fprintf(stream, "%zu", gguf_get_arr_n(report->gguf, tokens)) : fputs("null", stream)) < 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "bos_token_id") != 0 || json_numeric_key(stream, report->gguf, "tokenizer.ggml.bos_token_id") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "eos_token_id") != 0 || json_numeric_key(stream, report->gguf, "tokenizer.ggml.eos_token_id") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "padding_token_id") != 0 || json_numeric_key(stream, report->gguf, "tokenizer.ggml.padding_token_id") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "unknown_token_id") != 0 || json_numeric_key(stream, report->gguf, "tokenizer.ggml.unknown_token_id") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "separator_token_id") != 0 || json_numeric_key(stream, report->gguf, "tokenizer.ggml.separator_token_id") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "chat_template_available") != 0 || json_bool(stream, has_chat_template(report->gguf)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "metadata_appears_incomplete") != 0 || json_bool(stream, tokens < 0) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "runtime_tokenization_verified") != 0 || json_bool(stream, false) != 0) return -1;
    if (token_types >= 0 && gguf_get_kv_type(report->gguf, token_types) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(report->gguf, token_types) == GGUF_TYPE_INT32) {
        const void * data = gguf_get_arr_data(report->gguf, token_types);
        const size_t length = gguf_get_arr_n(report->gguf, token_types);
        uint64_t counts[16] = {0};
        for (size_t index = 0; index < length; ++index) {
            int32_t type;
            memcpy(&type, (const int32_t *) data + index, sizeof(type));
            if (type >= 0 && type < 16) counts[type]++;
        }
        if (fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
            json_key(stream, "token_type_distribution") != 0 || fputc('{', stream) == EOF) return -1;
        bool first = true;
        for (int type = 0; type < 16; ++type) {
            if (counts[type] == 0) continue;
            if (first) first = false; else if (fputc(',', stream) == EOF) return -1;
            if (fprintf(stream, "\"%d\": ", type) < 0 || json_number_u64(stream, counts[type]) != 0) return -1;
        }
        if (fputc('}', stream) == EOF) return -1;
    }
    if (newline(stream, level) != 0 || fputc('}', stream) == EOF) return -1;
    return 0;
}

static uint64_t fnv1a(const char * value) {
    uint64_t hash = UINT64_C(14695981039346656037);
    while (*value != 0) {
        hash ^= (unsigned char) *value++;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int json_pattern_status(FILE * stream, const char * value, const char * pattern) {
    return json_string(stream, strstr(value, pattern) == NULL ? "not_detected" : "detected");
}

static int json_template_item(FILE * stream, const struct pfcl_report * report,
                              const char * key, const char * value, size_t array_index,
                              unsigned level) {
    if (newline(stream, level) != 0 || fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "key") != 0 || json_string(stream, key) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "name") != 0 || json_string(stream,
            strchr(key, '.') == NULL ? key : strrchr(key, '.') + 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "array_index") != 0 ||
        (array_index == SIZE_MAX ? fputs("null", stream) == EOF :
         fprintf(stream, "%zu", array_index) < 0) ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "content_bytes_approx") != 0 || fprintf(stream, "%zu", strlen(value)) < 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "hash") != 0 || fputc('"', stream) == EOF ||
        fprintf(stream, "fnv1a64:%016" PRIx64, fnv1a(value)) < 0 || fputc('"', stream) == EOF ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "indicator_status") != 0 || json_string(stream, pfcl_template_status(value)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "tool_call_pattern") != 0 ||
        json_pattern_status(stream, value, "tool") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "tool_result_pattern") != 0 ||
        json_pattern_status(stream, value, "tool_result") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "analysis_pattern") != 0 ||
        json_pattern_status(stream, value, "analysis") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "final_answer_pattern") != 0 ||
        json_pattern_status(stream, value, "final") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "thinking_pattern") != 0 ||
        json_pattern_status(stream, value, "think") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "json_pattern") != 0 ||
        json_pattern_status(stream, value, "json") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "constrained_output_pattern") != 0 ||
        json_pattern_status(stream, value, "grammar") != 0) return -1;
    if (report->options.chat_template &&
        (fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
         json_key(stream, "content") != 0 || json_string(stream, value) != 0)) return -1;
    if (newline(stream, level) != 0 || fputc('}', stream) == EOF) return -1;
    return 0;
}

static int json_templates(FILE * stream, const struct pfcl_report * report, unsigned level) {
    const int64_t count = gguf_get_n_kv(report->gguf);
    size_t templates = 0;
    for (int64_t id = 0; id < count; ++id) {
        if (strstr(gguf_get_key(report->gguf, id), "chat_template") == NULL) continue;
        const enum gguf_type type = gguf_get_kv_type(report->gguf, id);
        if (type == GGUF_TYPE_STRING) templates++;
        else if (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(report->gguf, id) == GGUF_TYPE_STRING) {
            templates += gguf_get_arr_n(report->gguf, id);
        }
    }
    if (fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "available") != 0 || json_bool(stream, templates != 0) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "count") != 0 || fprintf(stream, "%zu", templates) < 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "templates") != 0 || fputc('[', stream) == EOF) return -1;
    bool first = true;
    for (int64_t id = 0; id < count; ++id) {
        const char * key = gguf_get_key(report->gguf, id);
        if (strstr(key, "chat_template") == NULL) continue;
        const enum gguf_type type = gguf_get_kv_type(report->gguf, id);
        if (type == GGUF_TYPE_STRING) {
            if (!first && fputc(',', stream) == EOF) return -1;
            if (json_template_item(stream, report, key, gguf_get_val_str(report->gguf, id), SIZE_MAX, level + 2) != 0) return -1;
            first = false;
        } else if (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(report->gguf, id) == GGUF_TYPE_STRING) {
            for (size_t index = 0; index < gguf_get_arr_n(report->gguf, id); ++index) {
                if (!first && fputc(',', stream) == EOF) return -1;
                if (json_template_item(stream, report, key, gguf_get_arr_str(report->gguf, id, index), index, level + 2) != 0) return -1;
                first = false;
            }
        }
    }
    if (!first && newline(stream, level + 1) != 0) return -1;
    if (fputs("]", stream) == EOF || newline(stream, level) != 0 || fputc('}', stream) == EOF) return -1;
    return 0;
}

static bool templates_contain(const struct pfcl_report * report, const char * pattern) {
    for (int64_t id = 0; id < gguf_get_n_kv(report->gguf); ++id) {
        if (strstr(gguf_get_key(report->gguf, id), "chat_template") == NULL) continue;
        const enum gguf_type type = gguf_get_kv_type(report->gguf, id);
        if (type == GGUF_TYPE_STRING && strstr(gguf_get_val_str(report->gguf, id), pattern) != NULL) return true;
        if (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(report->gguf, id) == GGUF_TYPE_STRING) {
            for (size_t index = 0; index < gguf_get_arr_n(report->gguf, id); ++index) {
                if (strstr(gguf_get_arr_str(report->gguf, id, index), pattern) != NULL) return true;
            }
        }
    }
    return false;
}

static int json_capabilities(FILE * stream, const struct pfcl_report * report, unsigned level) {
    const bool tools = templates_contain(report, "tool") || templates_contain(report, "function_call");
    const bool thinking = templates_contain(report, "think") || templates_contain(report, "analysis") ||
                          templates_contain(report, "reasoning");
    const char * architecture = get_architecture(report->gguf);
    const bool qwen_protocol = tools && architecture != NULL && strncmp(architecture, "qwen", 4) == 0;
    if (fputc('{', stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "details_included") != 0 ||
        json_bool(stream, report->options.capabilities) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "inspection_mode") != 0 ||
        json_string(stream, "static_metadata_and_template_only") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "tool_calling") != 0 || fputs("{", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "template_indicators") != 0 || json_string(stream, tools ? "detected" : "not_detected") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "protocol_hint") != 0 || json_string(stream, qwen_protocol ? "qwen-like" : NULL) != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "backend_compatible") != 0 || json_string(stream, "unknown") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "runtime_verified") != 0 || json_bool(stream, false) != 0 ||
        newline(stream, level + 1) != 0 || fputs("},", stream) == EOF || newline(stream, level + 1) != 0 ||
        json_key(stream, "thinking") != 0 || fputs("{", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "template_indicators") != 0 || json_string(stream, thinking ? "detected" : "not_detected") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "configuration_hint") != 0 || json_string(stream, thinking ? "possible" : "unknown") != 0 ||
        fputs(",", stream) == EOF || newline(stream, level + 2) != 0 ||
        json_key(stream, "runtime_verified") != 0 || json_bool(stream, false) != 0 ||
        newline(stream, level + 1) != 0 || fputc('}', stream) == EOF || newline(stream, level) != 0 || fputc('}', stream) == EOF) return -1;
    return 0;
}

int pfcl_write_json(FILE * stream, const struct pfcl_report * report) {
    const int64_t kv_count = gguf_get_n_kv(report->gguf);
    const int64_t tensor_count = gguf_get_n_tensors(report->gguf);
    const bool split_count = find_key(report->gguf, "split.count") >= 0;
    const bool split_no = find_key(report->gguf, "split.no") >= 0;
    if (stream == NULL || report == NULL || report->gguf == NULL) return -1;
    if (fputc('{', stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "schema_version") != 0 || json_string(stream, "1.0") != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "inspector") != 0 || fputs("{\"name\": \"pfcl-inspect\", \"version\": \"0.1.0\"}", stream) == EOF ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "file") != 0 || fputc('{', stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "path") != 0 || json_string(stream, report->path) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "name") != 0 || json_string(stream, report->filename) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "size_bytes") != 0 || json_number_u64(stream, report->file_size) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "modified_time_unix_seconds") != 0 ||
        (report->modified_time_available ? json_i64(stream, report->modified_time) : fputs("null", stream)) == EOF ||
        newline(stream, 1) != 0 || fputc('}', stream) == EOF ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "gguf") != 0 || fputc('{', stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "version") != 0 || json_number_u64(stream, gguf_get_version(report->gguf)) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "alignment") != 0 || fprintf(stream, "%zu", gguf_get_alignment(report->gguf)) < 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "metadata_key_count") != 0 || json_i64(stream, kv_count) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "tensor_count") != 0 || json_i64(stream, tensor_count) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "appears_split") != 0 || json_bool(stream, split_count || split_no) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "split_index") != 0 || json_numeric_key(stream, report->gguf, "split.no") != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "split_count") != 0 || json_numeric_key(stream, report->gguf, "split.count") != 0 ||
        newline(stream, 1) != 0 || fputc('}', stream) == EOF ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "model") != 0 || json_model_object(stream, report, 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "architecture") != 0 || json_architecture(stream, report, 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "parameters") != 0 || fputc('{', stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "metadata_declared") != 0 ||
        (report->declared_parameters_available ? json_number_u64(stream, report->declared_parameters) : fputs("null", stream)) == EOF ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "tensor_elements") != 0 ||
        (report->tensor_elements_overflow ? fputs("null", stream) : json_number_u64(stream, report->tensor_elements)) == EOF ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "estimated") != 0 || fputs("null", stream) == EOF ||
        newline(stream, 1) != 0 || fputc('}', stream) == EOF ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "quantization") != 0 || json_quantization(stream, report, 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "memory_estimate") != 0 || json_memory_estimate(stream, report, 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "tensors") != 0 || fputc('{', stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "details_included") != 0 || json_bool(stream, report->options.tensors) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "items") != 0 || json_tensor_list(stream, report, 2) != 0 ||
        newline(stream, 1) != 0 || fputc('}', stream) == EOF ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "tokenizer") != 0 || json_tokenizer(stream, report, 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "chat_templates") != 0 || json_templates(stream, report, 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "capabilities") != 0 || json_capabilities(stream, report, 1) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "verification") != 0 || fputs("{", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "metadata_parsed") != 0 || json_bool(stream, true) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "tensor_descriptors_parsed") != 0 || json_bool(stream, true) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "structural_checks_passed") != 0 || json_bool(stream, true) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "tensor_payload_present") != 0 || json_bool(stream, report->payload_complete) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "tensor_payload_integrity_verified") != 0 || json_bool(stream, false) != 0 ||
        fputs(",", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "cryptographic_hash_computed") != 0 || json_bool(stream, false) != 0 ||
        newline(stream, 1) != 0 || fputs("},", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "metadata") != 0 || fputs("{", stream) == EOF || newline(stream, 2) != 0 ||
        json_key(stream, "entries") != 0 || fputc('[', stream) == EOF) return -1;
    for (int64_t id = 0; id < kv_count; ++id) {
        if (id != 0 && fputc(',', stream) == EOF) return -1;
        if (newline(stream, 2) != 0 || json_metadata_entry(stream, report, id, 2) != 0) return -1;
    }
    if (kv_count > 0 && newline(stream, 2) != 0) return -1;
    if (fputs("]", stream) == EOF || newline(stream, 1) != 0 || fputs("},", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "warnings") != 0 || fputs("[", stream) == EOF) return -1;
    bool warning_written = false;
    if (split_count != split_no) {
        if (json_string(stream, "inconsistent split metadata: expected both split.no and split.count") != 0) return -1;
        warning_written = true;
    }
    if (!report->payload_complete) {
        if ((warning_written && fputs(", ", stream) == EOF) ||
            json_string(stream, "tensor payload appears truncated; descriptors parsed successfully") != 0) return -1;
        warning_written = true;
    }
    if (get_architecture(report->gguf) == NULL) {
        if ((warning_written && fputs(", ", stream) == EOF) ||
            json_string(stream, "general.architecture is missing") != 0) return -1;
    }
    if (fputs("],", stream) == EOF || newline(stream, 1) != 0 ||
        json_key(stream, "errors") != 0 || fputs("[]", stream) == EOF || newline(stream, 0) != 0 ||
        fputs("}\n", stream) == EOF) return -1;
    return 0;
}
