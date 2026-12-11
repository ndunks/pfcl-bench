# GGUF Inspection Schema

`pfcl-inspect` emits schema version `1.0` in JSON and uses the same data for human-readable output. Inspection is static and uses `gguf_init_from_file()` with `no_alloc = true`. It reads the GGUF metadata and tensor descriptors but does not allocate or read tensor payloads into memory.

## CLI

```bash
pfcl-inspect model.gguf
pfcl-inspect model.gguf --format json
pfcl-inspect model.gguf --format json --tensors
pfcl-inspect model.gguf --tokenizer --format json
pfcl-inspect model.gguf --template --format json
pfcl-inspect model.gguf --capabilities --format json
pfcl-inspect model.gguf --outfile model-info.json
```

The default format is `pretty`. An output filename ending in `.json` selects JSON unless `--format` is explicit. Options can be combined. `--tensors` includes every tensor descriptor, `--tokenizer` includes large vocabulary-related arrays, and `--template` includes complete template content. A default JSON report still preserves the type and length of omitted arrays and records `value_omitted` with an explanation.

Successful JSON on stdout contains only JSON. Diagnostics and errors go to stderr. Exit codes are:

| Code | Meaning |
| --- | --- |
| 0 | Inspection succeeded |
| 2 | Invalid command-line arguments |
| 3 | File access or output failure |
| 4 | Invalid or malformed GGUF |
| 5 | Unsupported GGUF version |
| 6 | Internal failure |

## Top-level objects

- `schema_version`: JSON schema version.
- `inspector`: Tool name and version.
- `file`: Original path, base name, byte size, and modification time in Unix seconds when available.
- `gguf`: GGUF version, alignment, counts, and split-shard fields.
- `model`: All metadata under `general.*`, keyed without the `general.` prefix.
- `architecture`: `general.architecture` and all dynamically discovered architecture-prefixed metadata.
- `parameters`: Metadata-declared, tensor-derived, and estimated parameter counts. These are deliberately separate.
- `quantization`: Actual GGML tensor types, counts, element counts, and estimated storage bytes. Each type includes `nominal_bits_per_element`, derived from the GGML type name, and `storage_bits_per_element`, calculated from the official GGML block size and block byte size. Storage width includes quantization scales and other block metadata, so it can exceed the nominal width (for example, Q4_K is nominally 4-bit and stores 4.5 bits per tensor element). `file_type_name` maps the numeric `general.file_type` recipe to the pinned llama.cpp quantization vocabulary, including values such as `Q4_K_M`, `IQ2_M`, and `MXFP4_MOE`. It does not infer quantization from a filename.
- `memory_estimate`: Descriptor-derived weight storage plus F16 K/V cache estimates. The default estimate uses the pinned llama.cpp runtime context default of 512 tokens, capped by the model context. A separate dense estimate uses the model's declared context length. Weights and KV cache are kept separate, and `weights_plus_default_kv_bytes` is also reported as a fully offloaded device/VRAM estimate.
- `tensors`: Descriptor summaries and, with `--tensors`, one item for every tensor.
- `tokenizer`: Tokenizer identifiers, vocabulary size, special IDs, type distribution, and completeness clues.
- `chat_templates`: Template count, names/keys, approximate UTF-8 byte lengths, FNV-1a fingerprints, and detected text-pattern status. Content is present only with `--template`.
- `capabilities`: Static template/protocol clues, with `runtime_verified` always `false`.
- `verification`: What was and was not verified.
- `metadata`: Every GGUF metadata key, including unknown keys, type, value, and array details.
- `warnings`: Structural caveats and incomplete or inconsistent metadata notices.
- `errors`: Reserved for structured nonfatal errors; successful inspections currently return an empty array.

Unavailable scalar values are `null`. Known-empty collections are empty arrays or objects. Unknown metadata is never filtered from `metadata.entries`.

## Parameter semantics

`tensors.element_count` and `parameters.tensor_elements` are sums of tensor dimensions using overflow checks. They count stored tensor elements. This is not guaranteed to equal a model's logical parameter count because shared weights, adapters, quantization layouts, duplicate representation tensors, or split shards can change the relationship. A split file also represents only the tensors in that shard. `general.parameter_count`, when present, remains separate as `parameters.metadata_declared`.

## Integrity semantics

A successful inspection means the official GGML reader parsed the header, metadata, and tensor descriptors. The reader checks duplicate metadata keys, duplicate tensor names, dimensions, type/block constraints, descriptor offsets, and size arithmetic. PFCL additionally checks that the file extent reaches the end implied by the tensor descriptors.

Memory estimates are not allocation measurements. Weight memory is the sum of tensor storage sizes and excludes GGUF metadata, alignment gaps, runtime graph buffers, temporary scratch, quantization workspaces, and allocator padding. KV cache assumes F16 K and V and a dense upper bound across all declared layers. Sliding-window attention, shared K/V layers, recurrent state, quantized KV cache, and backend-specific layouts can reduce or change actual use. CPU-only use should treat the combined value as a lower bound on resident model memory; full GPU offload may use approximately the combined value in VRAM, plus omitted runtime overhead. Device placement is not detected by this static tool.

The inspector does not read tensor payload bytes and does not compute a cryptographic file hash. Therefore `tensor_payload_integrity_verified` and `cryptographic_hash_computed` remain `false`. A large file can be malformed at the payload level yet still have valid descriptors; this tool does not claim otherwise.

The public GGUF API in the pinned version exposes string contents as C strings without an accompanying byte length. Invalid UTF-8 bytes are escaped in JSON, but an embedded NUL in a metadata string cannot be preserved through that public accessor. This limitation is not worked around with a private or custom binary parser.

## Capability clues

Template pattern detection can report `detected`, `not_detected`, or `unknown`. Tokens such as `tools`, `tool_calls`, `analysis`, `think`, `final`, and `reasoning_content` are clues only. They are not proof of training, backend support, correct protocol behavior, or runtime function-calling ability. Runtime verification is explicitly disabled in this static inspector.

## Example

This abbreviated realistic output illustrates the schema:

```json
{
  "schema_version": "1.0",
  "inspector": {"name": "pfcl-inspect", "version": "0.1.0"},
  "file": {
    "path": "models/tiny.gguf",
    "name": "tiny.gguf",
    "size_bytes": 1344,
    "modified_time_unix_seconds": 1735689600
  },
  "gguf": {
    "version": 3,
    "alignment": 32,
    "metadata_key_count": 30,
    "tensor_count": 2,
    "appears_split": true,
    "split_index": 0,
    "split_count": 2
  },
  "model": {
    "architecture": "testarch",
    "name": "PFCL Tiny Fixture",
    "parameter_count": 24
  },
  "architecture": {
    "name": "testarch",
    "configuration": {
      "context_length": 2048,
      "embedding_length": 4,
      "block_count": 1
    }
  },
  "parameters": {
    "metadata_declared": 24,
    "tensor_elements": 80,
    "estimated": null
  },
  "quantization": {
    "file_type": 1,
    "file_type_name": "F16",
    "quantized_tensor_count": 1,
    "non_quantized_tensor_count": 1,
    "payload_bytes_without_padding": 132,
    "types": [
      {"name": "f32", "nominal_bits_per_element": 32, "storage_bits_per_element": 32, "block_size": 1, "block_bytes": 4, "tensor_count": 1, "element_count": 16, "storage_bytes": 64},
      {"name": "q8_0", "nominal_bits_per_element": 8, "storage_bits_per_element": 8.5, "block_size": 32, "block_bytes": 34, "tensor_count": 1, "element_count": 64, "storage_bytes": 68}
    ]
  },
  "memory_estimate": {
    "basis": "tensor_descriptors_plus_default_f16_kv_cache",
    "weight_storage_bytes": 132,
    "weight_coverage": "single_file",
    "kv_cache": {
      "method": "dense_f16_upper_bound",
      "key_type": "f16",
      "value_type": "f16",
      "default_context_tokens": 512,
      "default_bytes": 4096,
      "model_context_tokens": 2048,
      "model_context_bytes": 16384
    },
    "weights_plus_default_kv_bytes": 4228,
    "fully_offloaded_device_bytes": 4228,
    "runtime_overhead_included": false,
    "offload_aware": false
  },
  "tokenizer": {
    "model": "test-bpe",
    "vocabulary_size": 4,
    "chat_template_available": true,
    "runtime_tokenization_verified": false
  },
  "capabilities": {
    "tool_calling": {
      "template_indicators": "detected",
      "protocol_hint": null,
      "backend_compatible": "unknown",
      "runtime_verified": false
    },
    "thinking": {
      "template_indicators": "detected",
      "configuration_hint": "possible",
      "runtime_verified": false
    }
  },
  "verification": {
    "metadata_parsed": true,
    "tensor_descriptors_parsed": true,
    "structural_checks_passed": true,
    "tensor_payload_present": true,
    "tensor_payload_integrity_verified": false,
    "cryptographic_hash_computed": false
  },
  "metadata": {"entries": []},
  "warnings": ["inconsistent split metadata: expected both split.no and split.count"],
  "errors": []
}
```
