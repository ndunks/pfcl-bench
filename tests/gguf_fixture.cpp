#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc != 2 && (argc != 3 || std::strcmp(argv[2], "--metadata-variant") != 0)) {
        return 2;
    }
    const bool metadata_variant = argc == 3;

    struct gguf_context * gguf = gguf_init_empty();
    if (gguf == nullptr) {
        return 3;
    }
    gguf_set_val_str(gguf, "general.architecture", "testarch");
    gguf_set_val_str(gguf, "general.name",
        metadata_variant ? "PFCL Metadata Variant" : "PFCL Tiny Fixture");
    if (metadata_variant) {
        gguf_set_val_str(gguf, "vendor.fixture.metadata_variant", "different metadata");
    }
    gguf_set_val_str(gguf, "general.license.name", "CC0-1.0");
    gguf_set_val_u64(gguf, "general.parameter_count", 24);
    gguf_set_val_u32(gguf, "general.file_type", 1);
    gguf_set_val_u32(gguf, "general.quantization_version", 2);
    gguf_set_val_u8(gguf, "vendor.uint8", 8);
    gguf_set_val_i8(gguf, "vendor.int8", -8);
    gguf_set_val_u16(gguf, "vendor.uint16", 16);
    gguf_set_val_i16(gguf, "vendor.int16", -16);
    gguf_set_val_i64(gguf, "vendor.int64", -64);
    gguf_set_val_f32(gguf, "vendor.float32", 3.5f);
    gguf_set_val_f64(gguf, "vendor.float64", 6.25);
    gguf_set_val_bool(gguf, "vendor.enabled", true);
    gguf_set_val_str(gguf, "vendor.unknown", "preserve me");
    gguf_set_val_u32(gguf, "testarch.context_length", 2048);
    gguf_set_val_u32(gguf, "testarch.embedding_length", 4);
    gguf_set_val_u32(gguf, "testarch.block_count", 1);
    gguf_set_val_u32(gguf, "testarch.attention.head_count", 2);
    gguf_set_val_u32(gguf, "testarch.attention.head_count_kv", 1);
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "test-bpe");
    gguf_set_val_str(gguf, "tokenizer.ggml.pre", "default");
    const char * tokens[] = {"<unk>", "<bos>", "hello", "tool"};
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 4);
    const int32_t token_types[] = {2, 3, 1, 1};
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, 4);
    gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 2);
    const char * languages[] = {"en", "tr"};
    gguf_set_arr_str(gguf, "general.languages", languages, 2);
    gguf_set_val_str(gguf, "tokenizer.chat_template",
        "{% for message in messages %}{{ message.content }}{% endfor %}<tool_call>{{ tools }}<think>analysis</think><final>");
    const char * templates[] = {"default {{ messages }}", "alternate tools={{ tools }}"};
    gguf_set_arr_str(gguf, "tokenizer.chat_templates", templates, 2);
    gguf_set_val_u32(gguf, "split.no", 0);
    gguf_set_val_u32(gguf, "split.count", 2);

    struct ggml_init_params params = {
        .mem_size = 1024 * 1024,
        .mem_buffer = nullptr,
        .no_alloc = false,
    };
    struct ggml_context * tensor_context = ggml_init(params);
    if (tensor_context == nullptr) {
        gguf_free(gguf);
        return 4;
    }
    struct ggml_tensor * embeddings = ggml_new_tensor_2d(tensor_context, GGML_TYPE_F32, 4, 4);
    struct ggml_tensor * query = ggml_new_tensor_2d(tensor_context, GGML_TYPE_Q8_0, 32, 2);
    if (embeddings == nullptr || query == nullptr) {
        ggml_free(tensor_context);
        gguf_free(gguf);
        return 5;
    }
    ggml_set_name(embeddings, "token_embd.weight");
    ggml_set_name(query, "blk.0.attn_q.weight");
    float * embedding_data = static_cast<float *>(embeddings->data);
    for (int index = 0; index < 16; ++index) {
        embedding_data[index] = static_cast<float>(index);
    }
    unsigned char * query_data = static_cast<unsigned char *>(query->data);
    for (size_t index = 0; index < ggml_nbytes(query); ++index) {
        query_data[index] = 0;
    }
    gguf_add_tensor(gguf, embeddings);
    gguf_add_tensor(gguf, query);
    gguf_set_tensor_data(gguf, "token_embd.weight", embeddings->data);
    gguf_set_tensor_data(gguf, "blk.0.attn_q.weight", query->data);

    const bool ok = gguf_write_to_file(gguf, argv[1], false);
    ggml_free(tensor_context);
    gguf_free(gguf);
    if (!ok) {
        std::fprintf(stderr, "failed to write fixture\n");
        return 6;
    }
    return 0;
}
