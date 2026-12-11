# Agentic Engineering Task: Build a Complete GGUF Inspector for PFCL

## 1. Role

Act as a senior systems programmer specializing in C17, binary file formats, model architecture metadata, and low-level AI inference infrastructure.

Your task is to design, implement, test, and document a complete GGUF inspection tool for **PFCL (Pure Function Call Leaderboard)**.

Do not merely provide recommendations or example snippets. Work directly in the repository, inspect the existing codebase, implement the solution, build it, run tests, fix errors, and deliver a working application.

Make reasonable engineering decisions independently. Do not stop to ask for approval for ordinary implementation details.

## 2. Project Context

PFCL (Pure Function Call Leaderboard) benchmarks small language models, particularly models running on constrained hardware such as CPU-only machines with 4 GB RAM.

The GGUF inspector is the first component of PFCL. It must inspect model files without loading model weights into inference memory.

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

## 3. Technology and Constraints

### Required technology

- Language: C17.
- Compiler: Clang or GCC.
- Build system: CMake.
- Build generator: Ninja-compatible.
- Dependency: GGUF/GGML API from the repository's `llama.cpp` submodule.
- Output: JSON and human-readable terminal output.
- Platform priority: Linux first, with portable design where practical.

### Important constraints

1. Do not load model tensor weights into memory.
2. Use the official GGUF API (`gguf.h`) rather than implementing a custom GGUF parser.
3. Do not require Python, Node.js, or other scripting runtimes.
4. Do not use CGO.
5. Keep the inspector independent from the inference runner.
6. Do not assume a particular model architecture.
7. Do not assume that metadata is trustworthy.
8. Avoid unnecessary dependencies.
9. Do not silently discard unknown metadata.
10. Do not fabricate information when metadata is missing.

Use `gguf_init_from_file()` with `no_alloc = true` where supported by the pinned GGML version. Confirm the actual ownership and cleanup requirements from the checked-out headers and implementation.

## 4. First: Inspect the Existing Repository

Before implementation:

1. Examine the repository structure.
2. Inspect `.gitmodules` and determine the current `llama.cpp` submodule state.
3. Inspect the actual checked-out `gguf.h`, `ggml.h`, and related implementation.
4. Identify the available GGUF API functions and their exact signatures.
5. Inspect the upstream CMake targets and include directories.
6. Determine the minimum supported compiler and C standard.
7. Identify existing conventions, naming, and error-handling patterns.

Do not rely on API signatures from memory or outdated documentation.

If the submodule is missing, report that clearly and implement the project configuration so it can be initialized using:

`git submodule update --init --recursive`

Do not silently substitute a custom GGUF parser.

## 5. Application Interface

Create an executable named `pfcl-inspect`.

Expected CLI:

```bash
pfcl-inspect inspect model.gguf

pfcl-inspect inspect model.gguf --format json

pfcl-inspect inspect model.gguf --format pretty

pfcl-inspect inspect model.gguf --output model-info.json

pfcl-inspect inspect model.gguf --summary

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

JSON output must be machine-readable, deterministic, and suitable for consumption by the PFCL Go CLI.

Errors should go to stderr. Successful JSON output should contain only JSON on stdout unless an output file is specified.

Use meaningful exit codes. At minimum distinguish:

- Successful inspection.
- Invalid CLI arguments.
- File access failure.
- Invalid or malformed GGUF.
- Unsupported or incomplete metadata.
- Internal failure.

## 6. Inspection Requirements

Implement the following inspection modules.

### 6.1 File Information

Extract:

- Original file path.
- File name.
- File size in bytes.
- File size in human-readable units.
- File modification time when available.
- File readability.
- GGUF version.
- Metadata key count.
- Tensor count.
- Whether the file appears to be a split GGUF shard.
- Split shard information when available.

Do not assume that a single GGUF file represents the complete model.

Inspect metadata related to split files, including relevant `split.*` keys if present.

Do not claim the entire model is available merely because one shard can be parsed.

### 6.2 General Model Metadata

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

### 6.3 Architecture Metadata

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

### 6.4 Parameter Count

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

### 6.5 Quantization Information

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

### 6.6 Tensor Inspection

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

### 6.7 Tokenizer Information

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

### 6.8 Chat Template Inspection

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
- Thinking configuration.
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

### 6.10 Model Integrity and Structural Verification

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

## 8. JSON Output Schema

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

## 9. Internal Architecture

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

## 10. Security and Robustness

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

## 11. Build System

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

`PFCL_TEST_MODEL=/path/to/model.gguf`

Do not require users to download large models just to run the normal test suite.

If no real model is available, tests should still cover:

- CLI parsing.
- JSON formatting.
- Invalid input paths.
- Invalid GGUF files.
- Empty files.
- Truncated files.
- Malformed metadata where practical.

### Sanitizers

Test with:

- AddressSanitizer.
- UndefinedBehaviorSanitizer.

### Fuzzing

Where practical, add a fuzzing target for the inspector's input boundary.

Do not require fuzzing infrastructure for a normal build.

## 13. Documentation

Create:

- `README.md`
- `docs/architecture.md`
- `docs/gguf-inspection-schema.md`
- `docs/metadata-reference.md`
- `docs/security.md`
- `docs/limitations.md`

Document:

- Build instructions.
- Usage examples.
- JSON output.
- Supported metadata types.
- Architecture extraction behavior.
- Quantization interpretation.
- Memory behavior.
- Split GGUF limitations.
- Static capability detection limitations.
- What the inspector does not verify.
- How to run tests.

Clearly explain that static inspection does not prove runtime inference, tokenization, thinking, or function-calling capability.

## 14. Performance Requirements

The primary goal is lightweight inspection.

- Do not allocate model weights.
- Avoid unnecessary copies of large metadata arrays.
- Avoid reading tensor payloads during ordinary inspection.
- Avoid loading the entire file into memory.
- Stream JSON output where practical.
- Use efficient data structures for metadata and tensor summaries.

Measure and report:

- Inspection duration.
- Process peak RSS if practical.
- File size.
- Whether tensor payloads were loaded.

Do not claim constant-memory behavior if metadata or tensor descriptors are retained in memory.

## 15. Implementation Workflow

Work autonomously using the following phases.

### Phase 1 — Repository reconnaissance

Inspect actual source files and APIs. Write down relevant GGUF functions and build targets.

### Phase 2 — Architecture and schema

Design the internal data structures and JSON schema before implementing all modules.

### Phase 3 — Minimal working inspector

Implement:

- CLI.
- GGUF initialization.
- Basic file information.
- GGUF version.
- Metadata enumeration.
- Tensor enumeration.
- JSON output.

Build and run it.

### Phase 4 — Complete extraction

Implement architecture, parameter, quantization, tokenizer, template, and capability inspection.

### Phase 5 — Verification and robustness

Implement structural checks, safe arithmetic, defensive parsing, and error handling.

### Phase 6 — Tests and documentation

Add automated tests, sanitizer support, and documentation.

### Phase 7 — Final validation

Run a clean build and test suite.

If a real GGUF fixture is available, inspect it and validate the output.

Fix all compilation errors, warnings that indicate real defects, failing tests, and memory-safety issues.

## 16. Definition of Done

The task is complete only when:

- [ ] `pfcl-inspect` builds successfully.
- [ ] It uses the official GGUF API.
- [ ] It does not load model weights.
- [ ] It extracts generic GGUF metadata.
- [ ] It extracts tensor descriptors and quantization statistics.
- [ ] It extracts architecture-specific metadata.
- [ ] It extracts tokenizer information.
- [ ] It extracts chat templates.
- [ ] It detects tool-calling and thinking-related template clues conservatively.
- [ ] It distinguishes static detection from runtime verification.
- [ ] It supports JSON and terminal output.
- [ ] It has deterministic JSON output.
- [ ] It handles malformed input without crashing.
- [ ] It detects arithmetic overflow.
- [ ] It has automated tests.
- [ ] It has documentation.
- [ ] It builds and tests without requiring Python.
- [ ] It has a clear limitations document.

## 17. Final Agent Report

When finished, provide:

1. Summary of implemented functionality.
2. Final repository structure.
3. Important design decisions.
4. Build commands.
5. Test commands and results.
6. Example CLI usage.
7. Example JSON output.
8. Known limitations.
9. Remaining TODOs.
10. Confirmation that model weights were not loaded during inspection.

Do not report a test as passing unless you actually ran it.

Do not claim full GGUF integrity verification unless the implementation actually verifies tensor payloads.

Prioritize correctness, maintainability, and trustworthy output over implementing speculative features.