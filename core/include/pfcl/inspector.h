#ifndef PFCL_INSPECTOR_H
#define PFCL_INSPECTOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

struct gguf_context;

enum pfcl_exit_code {
    PFCL_EXIT_SUCCESS = 0,
    PFCL_EXIT_CLI = 2,
    PFCL_EXIT_FILE = 3,
    PFCL_EXIT_MALFORMED = 4,
    PFCL_EXIT_UNSUPPORTED = 5,
    PFCL_EXIT_INTERNAL = 6
};

enum pfcl_format {
    PFCL_FORMAT_PRETTY,
    PFCL_FORMAT_JSON
};

struct pfcl_options {
    const char * model_path;
    const char * outfile;
    enum pfcl_format format;
    bool format_explicit;
    bool tensors;
    bool tokenizer;
    bool chat_template;
    bool capabilities;
};

struct pfcl_report {
    struct gguf_context * gguf;
    char * path;
    char * filename;
    uint64_t file_size;
    int64_t modified_time;
    bool modified_time_available;
    uint64_t tensor_elements;
    bool tensor_elements_overflow;
    uint64_t tensor_payload_bytes;
    bool tensor_payload_bytes_overflow;
    uint64_t kv_cache_default_bytes;
    uint64_t kv_cache_model_context_bytes;
    uint64_t model_context_tokens;
    bool kv_cache_estimate_available;
    uint64_t declared_parameters;
    bool declared_parameters_available;
    bool payload_complete;
    struct pfcl_options options;
};

int pfcl_inspect_file(const struct pfcl_options * options, struct pfcl_report * report);
void pfcl_report_destroy(struct pfcl_report * report);
int pfcl_write_json(FILE * stream, const struct pfcl_report * report);
int pfcl_write_pretty(FILE * stream, const struct pfcl_report * report);
int pfcl_write_report(FILE * stream, const struct pfcl_report * report);

bool pfcl_mul_u64(uint64_t left, uint64_t right, uint64_t * result);
bool pfcl_add_u64(uint64_t left, uint64_t right, uint64_t * result);
const char * pfcl_template_status(const char * text);

#endif
