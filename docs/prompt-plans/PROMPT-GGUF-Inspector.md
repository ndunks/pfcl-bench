# Build a GGUF Inspector

## Role

Act as a senior systems programmer specializing in C17, binary file formats, AI LLM model architecture metadata, and low-level AI inference infrastructure.

Your task is to design, implement, test, and document a complete GGUF inspection tool for **PFCL (Pure Function Call Leaderboard) Benchmark Tools**.

Do not merely provide recommendations or example snippets. Work directly in the repository, inspect the existing codebase, implement the solution, build it, run tests, fix errors, and deliver a working application.

Make reasonable engineering decisions independently. Do not stop to ask for approval for ordinary implementation details.

## Project Context

PFCL-Bench small language models, particularly models running on constrained hardware such as CPU-only machines with 4 GB RAM.

The GGUF inspector is the first component of PFCL that will be built. It must inspect model files without loading the whole model weights into inference memory.

The inspector will eventually provide metadata to other PFCL components:

- Model identification and architecture.
- Parameter count and tensor information.
- Quantization format.
- Tokenizer information.
- Chat template inspection.
- Tool-calling and thinking-related metadata clues.
- Model file integrity and structural information.
- Hardware and inference preflight recommendations.

The inspector must be useful independently of the benchmark runner.

## Technology and Constraints

### Required technology

- Language: C17.
- Compiler: Clang or GCC.
- Build system: CMake.
- Build generator: Ninja-compatible.
- Dependency: GGUF/GGML API from the repository's `llama.cpp` submodule (`third_party/llama.cpp`).
- Output: JSON and human-readable terminal output.
- Platform priority: Linux first, with portable design where practical.

### Important constraints

- Do not load model tensor weights into memory.
- Use the official GGUF API (`gguf.h`) rather than implementing a custom GGUF parser.
- Keep the inspector independent from the inference runner.
- Do not assume a particular model architecture.
- Avoid unnecessary dependencies.
- Do not silently discard unknown metadata.

Use `gguf_init_from_file()` with `no_alloc = true` where supported by the pinned GGML version. 

## Application Interface

Create an executable named `pfcl-inspect`.

Expected CLI:

```bash
pfcl-inspect inspect model.gguf

pfcl-inspect inspect model.gguf --summary

pfcl-inspect inspect model.gguf --format json

pfcl-inspect inspect model.gguf --format pretty

pfcl-inspect inspect model.gguf --output model-info.json

pfcl-inspect inspect model.gguf --tensors

pfcl-inspect inspect model.gguf --tokenizer

pfcl-inspect inspect model.gguf --template

pfcl-inspect inspect model.gguf --capabilities

pfcl-inspect inspect model.gguf --verify

pfcl-inspect inspect model.gguf --strict
```

Support:

- `--help`
- `--version`
- `--format json|pretty`
- `--output FILE`
- `--summary`
- `--tensors`
- `--tokenizer`
- `--template`
- `--capabilities`
- `--verify`
- `--strict`

Define sensible combinations and document them.

Default behavior should produce a useful human-readable summary.

Errors should go to stderr. Successful JSON output should contain only JSON on stdout unless an output file is specified.

Use meaningful exit codes. At minimum distinguish:

- Successful inspection.
- Invalid CLI arguments.
- File access failure.
- Invalid or malformed GGUF.
- Unsupported or incomplete metadata.
- Internal failure.

## Inspection Requirements

Implement the following inspection modules.

### File Information

Extract:

- Original file path.
- File name.
- File size in bytes.
- File modification time when available.
- GGUF version.
- Metadata key count.
- Tensor count.
- Whether the file appears to be a split GGUF shard.
- Split shard information when available.

Do not assume that a single GGUF file represents the complete model.

Inspect metadata related to split files, including relevant `split.*` keys if present.

Do not claim the entire model is available merely because one shard can be parsed.

### General Model Metadata

Inspect relevant `general.*` metadata, including:

- `general.architecture`
- `general.name`
- `general.basename`
- `general.finetune`
- `general.description`
- `general.author`
- `general.organization`
- `general.version`
- `general.url`
- `general.repo_url`
- `general.license`
- `general.license.name`
- `general.license.link`
- `general.file_type`
- `general.quantization_version`
- `general.alignment`
- `general.type`
- `general.tags`
- `general.languages`
- `general.datasets`
- `general.parameter_count`
- `general.quantization`

Not every key exists in every model. Extract keys dynamically where appropriate instead of relying exclusively on a fixed list.

Preserve unknown metadata.

### Architecture Metadata

Identify the architecture using `general.architecture`.

Architecture-specific metadata is commonly prefixed with the architecture name.

Examples:

- `llama.*`
- `qwen2.*`
- `qwen3.*`
- `gemma.*`
- `gemma2.*`
- `phi3.*`
- `mistral.*`
- `mixtral.*`
- `deepseek2.*`
- `command-r.*`
- `falcon.*`

Extract architecture-specific metadata dynamically.

Recognize common model configuration fields when available:

- Context length.
- Embedding length.
- Block/layer count.
- Attention head count.
- Key/value head count.
- Feed-forward length.
- RoPE dimension.
- RoPE scaling configuration.
- Sliding window.
- Attention key length.
- Attention value length.
- Expert count.
- Experts used per token.
- Vocabulary size.

Do not hardcode architecture-specific assumptions into a universal parser.

Use metadata types and architecture definitions from the actual GGUF specification and GGML headers.

### Parameter Count

Calculate the total parameter count from tensor dimensions where feasible.

For every tensor:

- Read its name.
- Read its tensor type.
- Read its dimensions.
- Calculate its element count safely.
- Accumulate total elements with overflow checks.

Also capture `general.parameter_count` if present.

Keep these values distinct:

- Metadata-declared parameter count.
- Tensor-derived element count.
- Any estimated parameter count.

Do not assume that tensor element count is always equivalent to the model's logical parameter count. Explain the distinction in documentation.

Use 64-bit or wider safe arithmetic and detect overflow.

### Quantization Information

Extract:

- `general.file_type`.
- `general.quantization_version`.
- Per-tensor GGML type.
- Per-tensor element count.
- Quantization distribution.
- Tensor count by type.
- Quantized versus non-quantized tensor count.
- Estimated tensor payload size where it can be calculated safely.

Provide a useful summary, for example:

```text
F32:       12 tensors
F16:       24 tensors
Q4_K:     180 tensors
Q5_K:      12 tensors
Q6_K:       8 tensors
```

Do not infer the entire model's quantization from a filename.

Do not label a model Q4_K_M solely because its filename contains that string.

Use actual tensor types and metadata.

### Tensor Inspection

For every tensor, extract:

- Tensor name.
- Tensor type.
- Number of dimensions.
- Dimension values.
- Total element count.
- Estimated storage size.
- Relevant architecture role if confidently recognizable.

Provide a tensor summary grouped by GGML type.

Do not attempt to read or allocate tensor weights.

Tensor role classification is optional and must be marked as heuristic.

Examples of recognizable tensor naming patterns:

- Token embeddings.
- Output projection.
- Attention query/key/value/output.
- Feed-forward layers.
- Normalization weights.
- Expert weights.

Unknown tensor names must remain available in the raw output.

### Tokenizer Information

Inspect tokenizer-related metadata dynamically.

Examples include:

- `tokenizer.ggml.model`
- `tokenizer.ggml.pre`
- `tokenizer.ggml.tokens`
- `tokenizer.ggml.scores`
- `tokenizer.ggml.token_type`
- `tokenizer.ggml.merges`
- `tokenizer.ggml.bos_token_id`
- `tokenizer.ggml.eos_token_id`
- `tokenizer.ggml.padding_token_id`
- `tokenizer.ggml.unknown_token_id`
- `tokenizer.ggml.separator_token_id`
- `tokenizer.ggml.add_bos_token`
- `tokenizer.ggml.add_eos_token`
- `tokenizer.chat_template`

Report:

- Tokenizer model.
- Pre-tokenizer identifier.
- Vocabulary size.
- BOS/EOS/PAD/UNK token IDs where present.
- Special token metadata.
- Token type distribution.
- Whether a chat template exists.
- Whether tokenizer metadata appears incomplete.

Handle arrays correctly, including large token arrays.

Do not dump the full vocabulary by default.

Provide an optional detailed mode for tokenizer metadata.

Important: Reading tokenizer metadata is not equivalent to testing actual tokenization. Make that limitation explicit in the report.

### Chat Template Inspection

Extract the complete `tokenizer.chat_template` value when present.

Some GGUF files may contain multiple templates or template-related metadata.

Support string and array representations where applicable.

Report:

- Template availability.
- Template count where applicable.
- Template names or identifiers if available.
- Template content or content hash.
- Approximate template size.
- Recognized structural patterns.

Detect potential indicators for:

- Tool/function calling.
- Tool result messages.
- Assistant analysis/reasoning.
- Final-answer channels.
- Thinking configuration and modes.
- JSON output.
- Constrained output.

Do not treat text-pattern matching as proof of model capability.

For example, the presence of `tool_calls`, `tools`, `analysis`, or `think` in a template does not prove the model was trained to use those features.

Use confidence labels:

- `detected`: a relevant pattern exists.
- `not_detected`: no relevant pattern was found.
- `unknown`: insufficient information.

Keep the original template available in detailed output.

### 6.9 Tool-Calling and Thinking Clues

This module is particularly important for PFCL.

The inspector must distinguish:

1. Template support indicators.
2. Recognized protocol or token-format indicators.
3. Backend compatibility.
4. Actual runtime-verified capability.

At this stage, the inspector only performs static inspection.

It must never report runtime-verified tool calling.

Suggested JSON representation:

```json
{
  "capabilities": {
    "tool_calling": {
      "template_indicators": "detected",
      "protocol_hint": "qwen",
      "runtime_verified": false
    },
    "thinking": {
      "template_indicators": "detected",
      "configuration_hint": "possible",
      "runtime_verified": false
    }
  }
}
```

The protocol hint must be conservative and supported by recognizable evidence.

Avoid claiming that a model has native tool-calling capability based only on the existence of a chat template.

### Model Integrity and Structural Verification

Implement a structural verification mode.

Check:

- GGUF header readability.
- Supported GGUF version.
- Metadata key validity.
- Metadata value readability.
- Tensor descriptor validity.
- Tensor dimensions.
- Tensor type validity.
- Duplicate metadata keys if detectable.
- Duplicate tensor names if detectable.
- Invalid or suspicious dimensions.
- Arithmetic overflow.
- Inconsistent split metadata.
- Truncated or malformed structures where detectable.

Use the official GGUF reader's validation capabilities.

Do not implement a custom binary parser just to duplicate upstream validation.

If complete payload integrity cannot be verified without reading tensor data, report that limitation.

Distinguish:

- Metadata parsing successful.
- Tensor descriptors parsed.
- Structural checks passed.
- Tensor payload integrity verified.
- Cryptographic hash computed.

Do not claim a full integrity check when only metadata has been inspected.

Optionally support SHA-256 file hashing through a small, portable dependency or a clearly isolated platform implementation. Make hashing opt-in because it requires reading the entire file.

## 7. Dynamic Metadata Extraction

A complete inspector must not only extract a fixed set of known keys.

Implement generic metadata traversal.

For every metadata key, preserve:

- Key name.
- GGUF metadata type.
- Value.
- Array element type when applicable.
- Array length.
- Whether the value was omitted from the summary.

Support all GGUF metadata types exposed by the pinned GGUF API:

- UINT8
- INT8
- UINT16
- INT16
- UINT32
- INT32
- FLOAT32
- BOOL
- STRING
- ARRAY
- UINT64
- INT64
- FLOAT64

Use the actual enum names from the checked-out version.

Arrays must be serialized with the correct JSON type.

Avoid arbitrary truncation of metadata in machine-readable output.

For very large arrays, provide explicit options to include or omit their values while retaining their type and length.

Unknown keys and unknown future metadata must remain inspectable.

## JSON Output Schema

Design a versioned, documented JSON schema.

Suggested top-level structure:

```json
{
  "schema_version": "1.0",
  "inspector": {
    "name": "pfcl-inspect",
    "version": "0.1.0"
  },
  "file": {},
  "gguf": {},
  "model": {},
  "architecture": {},
  "parameters": {},
  "quantization": {},
  "tensors": {},
  "tokenizer": {},
  "chat_templates": {},
  "capabilities": {},
  "verification": {},
  "metadata": {},
  "warnings": [],
  "errors": []
}
```

This is an initial proposal, not a rigid schema. Improve it when necessary.

Requirements:

- Stable field names.
- Explicit units.
- Correct JSON numeric types.
- `null` for unavailable values.
- Empty arrays for known-empty collections.
- No fabricated defaults.
- Include schema version.
- Preserve unknown metadata.
- Separate raw metadata from derived interpretation.
- Keep machine-readable output independent of terminal formatting.

Document the schema in:

`docs/gguf-inspection-schema.md`

Include at least one realistic example output.

## Internal Architecture

Keep the implementation modular.

Suggested layout:

```text
core/
├── include/
│   └── pfcl/
│       ├── inspector.h
│       ├── gguf_reader.h
│       ├── metadata.h
│       ├── tensor.h
│       ├── tokenizer.h
│       ├── template.h
│       ├── capabilities.h
│       ├── verification.h
│       ├── json_writer.h
│       └── error.h
└── src/
    ├── main.c
    ├── cli/
    │   ├── arguments.c
    │   └── help.c
    ├── inspector/
    │   ├── inspector.c
    │   ├── file_info.c
    │   ├── gguf_reader.c
    │   ├── metadata.c
    │   ├── architecture.c
    │   ├── parameters.c
    │   ├── quantization.c
    │   ├── tensors.c
    │   ├── tokenizer.c
    │   ├── template.c
    │   ├── capabilities.c
    │   └── verification.c
    ├── output/
    │   ├── json_writer.c
    │   └── terminal.c
    └── util/
        ├── memory.c
        ├── string.c
        ├── filesystem.c
        └── error.c
```

You may adjust the layout if the existing repository has established conventions.

Design clean interfaces between modules.

Do not expose GGUF internal structures throughout the entire application unnecessarily.

All allocated resources must have clear ownership and cleanup paths.

## Security and Robustness

Treat every GGUF file as untrusted input.

Implement defensive handling for:

- Malformed files.
- Huge metadata arrays.
- Extremely long strings.
- Unexpected metadata types.
- Invalid tensor dimensions.
- Integer overflow.
- Allocation failures.
- Missing metadata.
- Duplicate keys.
- Inconsistent tensor descriptors.
- Truncated files.
- Invalid UTF-8 where applicable.

Requirements:

- Never use unchecked `malloc` results.
- Never trust metadata-provided lengths without bounds checks.
- Avoid fixed-size buffers for arbitrary metadata.
- Avoid unsafe string operations.
- Avoid format-string vulnerabilities.
- Avoid loading tensor payloads into RAM.
- Ensure all error paths clean up resources.
- Do not crash on malformed files.

Add configurable limits where appropriate, but make sure limits are documented and do not silently produce incomplete output.

Consider fuzz testing the inspector with malformed and randomly generated GGUF inputs.

## Build System

Integrate the inspector into the root CMake project.

Requirements:

- C17 for PFCL source.
- C++ enabled only as needed by llama.cpp.
- Link against the appropriate GGML target.
- Do not unnecessarily link the full llama inference library.
- Keep upstream build options compatible with the pinned submodule.
- Support Release and Debug configurations.
- Enable compiler warnings.
- Add optional AddressSanitizer and UndefinedBehaviorSanitizer builds.
- Add CTest integration.

Do not blindly copy old llama.cpp CMake options. Inspect the actual pinned version and use only supported options.

## 12. Testing

Create an automated test suite.

### Unit tests

Test:

- Metadata type conversion.
- JSON serialization.
- Integer overflow handling.
- Tensor element counting.
- Quantization aggregation.
- Architecture metadata extraction.
- Template pattern detection.
- Error handling.

### Integration tests

Use real GGUF files if available.

Support configurable test fixture paths, for example:

`PFCL_MODEL=./models/model.gguf`

Do not require users to download large models just to run the normal test suite.

If no real model is available, tests should still cover:

- CLI parsing.
- JSON formatting.
- Invalid input paths.
- Invalid GGUF files.
- Empty files.
- Truncated files.
- Malformed metadata where practical.

## Documentation

- Update or create related markdown files if necessary.