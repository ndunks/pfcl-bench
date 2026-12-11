#include "pfcl/inspector.h"
#include "pfcl/quantization.h"

#include "ggml.h"
#include "gguf.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static const char * string_key(const struct gguf_context * gguf, const char * key) {
    const int64_t id = gguf_find_key(gguf, key);
    if (id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_STRING) {
        return NULL;
    }
    return gguf_get_val_str(gguf, id);
}

static int scalar_numeric(const struct gguf_context * gguf, const char * key, uint64_t * value) {
    const int64_t id = gguf_find_key(gguf, key);
    if (id < 0) return 0;
    switch (gguf_get_kv_type(gguf, id)) {
        case GGUF_TYPE_UINT8: *value = gguf_get_val_u8(gguf, id); return 1;
        case GGUF_TYPE_UINT16: *value = gguf_get_val_u16(gguf, id); return 1;
        case GGUF_TYPE_UINT32: *value = gguf_get_val_u32(gguf, id); return 1;
        case GGUF_TYPE_UINT64: *value = gguf_get_val_u64(gguf, id); return 1;
        case GGUF_TYPE_INT8: { const int8_t item = gguf_get_val_i8(gguf, id); if (item < 0) return 0; *value = (uint64_t) item; return 1; }
        case GGUF_TYPE_INT16: { const int16_t item = gguf_get_val_i16(gguf, id); if (item < 0) return 0; *value = (uint64_t) item; return 1; }
        case GGUF_TYPE_INT32: { const int32_t item = gguf_get_val_i32(gguf, id); if (item < 0) return 0; *value = (uint64_t) item; return 1; }
        case GGUF_TYPE_INT64: { const int64_t item = gguf_get_val_i64(gguf, id); if (item < 0) return 0; *value = (uint64_t) item; return 1; }
        default: return 0;
    }
}

static const char * tensor_role(const char * name) {
    if (strstr(name, "token_embd") != NULL) return "token embeddings";
    if (strstr(name, "output.weight") != NULL) return "output projection";
    if (strstr(name, "attn_q") != NULL) return "attention query";
    if (strstr(name, "attn_k") != NULL) return "attention key";
    if (strstr(name, "attn_v") != NULL) return "attention value";
    if (strstr(name, "attn_output") != NULL) return "attention output";
    if (strstr(name, "ffn") != NULL) return "feed-forward";
    if (strstr(name, "norm") != NULL) return "normalization";
    return "unknown";
}

static int print_bytes(FILE * stream, uint64_t bytes) {
    const double value = (double) bytes;
    if (bytes >= UINT64_C(1073741824)) {
        return fprintf(stream, "%.2f GiB (%" PRIu64 " bytes)", value / 1073741824.0, bytes) < 0 ? -1 : 0;
    }
    if (bytes >= UINT64_C(1048576)) {
        return fprintf(stream, "%.2f MiB (%" PRIu64 " bytes)", value / 1048576.0, bytes) < 0 ? -1 : 0;
    }
    return fprintf(stream, "%.2f KiB (%" PRIu64 " bytes)", value / 1024.0, bytes) < 0 ? -1 : 0;
}

static int print_quantization(FILE * stream, const struct pfcl_report * report) {
    uint64_t counts[GGML_TYPE_COUNT] = {0};
    for (int64_t index = 0; index < gguf_get_n_tensors(report->gguf); ++index) {
        counts[gguf_get_tensor_type(report->gguf, index)]++;
    }
    if (fprintf(stream, "Quantization types:\n") < 0) return -1;
    for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
        if (counts[type] == 0) continue;
        const struct pfcl_quant_info quant = pfcl_quantization_info((enum ggml_type) type);
        if (fprintf(stream, "  %-12s %4d-bit", ggml_type_name((enum ggml_type) type),
                    quant.nominal_bits_per_element) < 0 ||
            fprintf(stream, " (%g stored bits/element)  %" PRIu64 " tensors\n",
                    quant.storage_bits_per_element, counts[type]) < 0) {
            return -1;
        }
    }
    return 0;
}

int pfcl_write_pretty(FILE * stream, const struct pfcl_report * report) {
    const struct gguf_context * gguf = report->gguf;
    const char * architecture = string_key(gguf, "general.architecture");
    const char * name = string_key(gguf, "general.name");
    const int64_t tensor_count = gguf_get_n_tensors(gguf);
    uint64_t split_no = 0;
    uint64_t split_count = 0;
    const bool has_split_no = scalar_numeric(gguf, "split.no", &split_no) != 0;
    const bool has_split_count = scalar_numeric(gguf, "split.count", &split_count) != 0;

    if (fprintf(stream, "PFCL GGUF Inspector 0.1.0\n\n") < 0 ||
        fprintf(stream, "File\n  Path: %s\n  Name: %s\n  Size: %" PRIu64 " bytes\n",
                report->path, report->filename, report->file_size) < 0 ||
        fprintf(stream, "  Modified: %s%" PRId64 "\n", report->modified_time_available ? "unix " : "",
                report->modified_time) < 0 ||
        fprintf(stream, "  GGUF version: %u\n  Metadata keys: %" PRId64 "\n  Tensors: %" PRId64 "\n",
                gguf_get_version(gguf), gguf_get_n_kv(gguf), tensor_count) < 0) return -1;
    if (has_split_no || has_split_count) {
        if (fprintf(stream, "  Split shard: yes") < 0) return -1;
        if (has_split_no && fprintf(stream, " (index %" PRIu64 ")", split_no) < 0) return -1;
        if (has_split_count && fprintf(stream, " of %" PRIu64, split_count) < 0) return -1;
        if (fputs("; this file alone is not the complete model\n", stream) == EOF) return -1;
    }

    if (fprintf(stream, "\nModel\n  Name: %s\n  Architecture: %s\n",
                name == NULL ? "(unavailable)" : name,
                architecture == NULL ? "(unavailable)" : architecture) < 0) return -1;
    if (architecture != NULL) {
        const size_t prefix_length = strlen(architecture);
        for (int64_t id = 0; id < gguf_get_n_kv(gguf); ++id) {
            const char * key = gguf_get_key(gguf, id);
            if (strncmp(key, architecture, prefix_length) == 0 && key[prefix_length] == '.' &&
                (strstr(key, "context_length") != NULL || strstr(key, "embedding_length") != NULL ||
                 strstr(key, "block_count") != NULL || strstr(key, "head_count") != NULL ||
                 strstr(key, "feed_forward_length") != NULL || strstr(key, "expert_count") != NULL ||
                 strstr(key, "vocab_size") != NULL)) {
                uint64_t value;
                if (scalar_numeric(gguf, key, &value)) {
                    if (fprintf(stream, "  %s: %" PRIu64 "\n", key + prefix_length + 1, value) < 0) return -1;
                }
            }
        }
    }

    if (fprintf(stream, "\nParameters\n  Metadata declared: ") < 0) return -1;
    if (report->declared_parameters_available) {
        if (fprintf(stream, "%" PRIu64 "\n", report->declared_parameters) < 0) return -1;
    } else if (fputs("unavailable\n", stream) == EOF) return -1;
    if (report->tensor_elements_overflow) {
        if (fputs("  Tensor-derived elements: overflow detected\n", stream) == EOF) return -1;
    } else if (fprintf(stream, "  Tensor-derived elements: %" PRIu64 "\n", report->tensor_elements) < 0) return -1;
    if (fputs("  Note: tensor elements need not equal logical parameter count.\n\nQuantization\n", stream) == EOF ||
        print_quantization(stream, report) != 0) return -1;
    uint64_t file_type = 0;
    if (scalar_numeric(gguf, "general.file_type", &file_type)) {
        const char * file_type_name = pfcl_file_type_name(file_type);
        if (fprintf(stream, "  File type: %s (code %" PRIu64 ")\n",
                    file_type_name == NULL ? "unknown" : file_type_name, file_type) < 0) return -1;
    }
    if (!report->tensor_payload_bytes_overflow) {
        if (fputs("  Estimated payload: ", stream) == EOF ||
            print_bytes(stream, report->tensor_payload_bytes) != 0 ||
            fputs(" (without padding)\n", stream) == EOF) return -1;
    }

    if (fputs("\nInference memory estimate\n", stream) == EOF) return -1;
    if (!report->tensor_payload_bytes_overflow) {
        const bool split_file = gguf_find_key(gguf, "split.no") >= 0 ||
                                gguf_find_key(gguf, "split.count") >= 0;
        if (fputs("  Weights: ", stream) == EOF ||
            print_bytes(stream, report->tensor_payload_bytes) != 0 ||
            fputs(split_file ? " (current shard only)\n" : " (tensor payload)\n", stream) == EOF) return -1;
    }
    if (report->kv_cache_estimate_available) {
        const uint64_t default_context = report->model_context_tokens < 512 ?
            report->model_context_tokens : 512;
        uint64_t combined = 0;
        const bool combined_available = !report->tensor_payload_bytes_overflow &&
            pfcl_add_u64(report->tensor_payload_bytes, report->kv_cache_default_bytes, &combined);
        if (fprintf(stream, "  KV cache, F16 K/V, default %" PRIu64 " tokens: ", default_context) < 0 ||
            print_bytes(stream, report->kv_cache_default_bytes) != 0 || fputc('\n', stream) == EOF ||
            fprintf(stream, "  KV cache, F16 K/V, model context %" PRIu64 " tokens: ",
                    report->model_context_tokens) < 0 ||
            print_bytes(stream, report->kv_cache_model_context_bytes) != 0 || fputc('\n', stream) == EOF ||
            (combined_available && (fputs("  Weights + default KV (fully offloaded VRAM): ", stream) == EOF ||
             print_bytes(stream, combined) != 0 || fputc('\n', stream) == EOF))) return -1;
    } else if (fputs("  KV cache: unavailable (required architecture metadata missing or unsupported)\n", stream) == EOF) return -1;
    if (fputs("  Excludes runtime, graph, scratch, and allocator overhead; VRAM depends on offload.\n",
              stream) == EOF) return -1;

    const char * tokenizer = string_key(gguf, "tokenizer.ggml.model");
    const int64_t tokens = gguf_find_key(gguf, "tokenizer.ggml.tokens");
    if (fprintf(stream, "\nTokenizer\n  Model: %s\n  Vocabulary size: ",
                tokenizer == NULL ? "(unavailable)" : tokenizer) < 0) return -1;
    if (tokens >= 0 && gguf_get_kv_type(gguf, tokens) == GGUF_TYPE_ARRAY) {
        if (fprintf(stream, "%zu\n", gguf_get_arr_n(gguf, tokens)) < 0) return -1;
    } else if (fputs("unavailable\n", stream) == EOF) return -1;
    if (fputs("  Runtime tokenization verified: no\n", stream) == EOF) return -1;
    if (report->options.tokenizer) {
        for (int64_t id = 0; id < gguf_get_n_kv(gguf); ++id) {
            const char * key = gguf_get_key(gguf, id);
            if (strncmp(key, "tokenizer.", 10) == 0) {
                const enum gguf_type type = gguf_get_kv_type(gguf, id);
                if (fprintf(stream, "  %s: %s", key, gguf_type_name(type)) < 0) return -1;
                if (type == GGUF_TYPE_ARRAY && fprintf(stream, "[%zu]", gguf_get_arr_n(gguf, id)) < 0) return -1;
                if (fputc('\n', stream) == EOF) return -1;
            }
        }
    }

    if (fputs("\nChat template\n", stream) == EOF) return -1;
    bool template_available = false;
    for (int64_t id = 0; id < gguf_get_n_kv(gguf); ++id) {
        if (strstr(gguf_get_key(gguf, id), "chat_template") == NULL) continue;
        const enum gguf_type type = gguf_get_kv_type(gguf, id);
        template_available = template_available || type == GGUF_TYPE_STRING ||
            (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(gguf, id) == GGUF_TYPE_STRING &&
             gguf_get_arr_n(gguf, id) != 0);
        if (!report->options.chat_template) continue;
        if (type == GGUF_TYPE_STRING) {
            if (fprintf(stream, "\n%s\n", gguf_get_val_str(gguf, id)) < 0) return -1;
        } else if (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(gguf, id) == GGUF_TYPE_STRING) {
            for (size_t index = 0; index < gguf_get_arr_n(gguf, id); ++index) {
                if (fprintf(stream, "\n[%zu]\n%s\n", index, gguf_get_arr_str(gguf, id, index)) < 0) return -1;
            }
        }
    }
    if (fputs("  Available: ", stream) == EOF ||
        fputs(template_available ? "yes\n" : "no\n", stream) == EOF) return -1;

    bool tool_clue = false;
    bool thinking_clue = false;
    for (int64_t id = 0; id < gguf_get_n_kv(gguf); ++id) {
        if (strstr(gguf_get_key(gguf, id), "chat_template") != NULL &&
            gguf_get_kv_type(gguf, id) == GGUF_TYPE_STRING) {
            const char * value = gguf_get_val_str(gguf, id);
            tool_clue = tool_clue || strstr(value, "tool") != NULL || strstr(value, "function_call") != NULL;
            thinking_clue = thinking_clue || strstr(value, "think") != NULL || strstr(value, "analysis") != NULL;
        }
    }
    if (fprintf(stream, "\nCapabilities (static clues only)\n  Tool-calling template indicators: %s\n  Thinking template indicators: %s\n  Runtime verified: no\n",
                tool_clue ? "detected" : "not detected", thinking_clue ? "detected" : "not detected") < 0) return -1;

    if (report->options.tensors) {
        if (fputs("\nTensors\n", stream) == EOF) return -1;
        for (int64_t index = 0; index < tensor_count; ++index) {
            const int64_t * dimensions = gguf_get_tensor_ne(gguf, index);
            int dimension_count = GGML_MAX_DIMS;
            while (dimension_count > 1 && dimensions[dimension_count - 1] == 1) dimension_count--;
            if (fprintf(stream, "  %s  %s  [", gguf_get_tensor_name(gguf, index),
                        ggml_type_name(gguf_get_tensor_type(gguf, index))) < 0) return -1;
            for (int dimension = 0; dimension < dimension_count; ++dimension) {
                if (dimension != 0 && fputc(',', stream) == EOF) return -1;
                if (fprintf(stream, "%" PRId64, dimensions[dimension]) < 0) return -1;
            }
            if (fprintf(stream, "]  %zu bytes  %s\n", gguf_get_tensor_size(gguf, index),
                        tensor_role(gguf_get_tensor_name(gguf, index))) < 0) return -1;
        }
    }

    if (fprintf(stream, "\nVerification\n  Metadata parsed: yes\n  Tensor descriptors parsed: yes\n  Structural checks passed: yes\n  Tensor payload present: %s\n  Tensor payload integrity verified: no (static inspection only)\n  Cryptographic hash computed: no\n",
                report->payload_complete ? "yes" : "no, file appears truncated") < 0) return -1;
    if (!report->payload_complete) {
        return fputs("  Warning: tensor payload appears incomplete.\n", stream) == EOF ? -1 : 0;
    }
    return 0;
}
