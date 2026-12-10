# BFCL-Bench Native Core

The native core is responsible for performance-sensitive and low-level operations:

- GGUF inspection.
- Model loading and unloading.
- Tokenization.
- Prompt rendering where supported.
- Token generation.
- Tool-call execution orchestration where appropriate.
- CPU and memory profiling.
- Optional GPU profiling.
- Raw benchmark event collection.
- Native execution result generation.

The native core must not implement leaderboard business logic, web API endpoints, or frontend behavior.


## GGUF inspection

Use the official GGUF API from GGML for static metadata inspection.

Use `no_alloc = true` where supported to avoid allocating tensor weight storage.

The inspector must distinguish:

- Metadata successfully parsed.
- Tensor descriptors successfully parsed.
- Structural validation completed.
- Tensor payload integrity verified.

Do not claim full file integrity when only metadata and tensor descriptors were inspected.

## Inference

Use the llama.cpp C API for model loading, vocabulary access, tokenization, and inference.

Keep inference backend implementation details behind PFCL interfaces.

Do not let llama.cpp-specific structures leak into unrelated Go packages or viewer code.

## Benchmark Correctness

Benchmark correctness is more important than implementation convenience.

### Deterministic datasets

- Store datasets in version-controlled JSONL where practical.
- Use stable case identifiers.
- Version dataset formats.
- Never expose expected answers to the model.
- Keep benchmark cases independent and reproducible.

### Metrics

Preserve individual measurements, including:

- Tool selection accuracy.
- Argument correctness.
- Schema validity.
- Tool restraint accuracy.
- Multi-tool correctness.
- Total correctness.
- Time to first token.
- Generation speed.
- Total latency.
- Input and output token counts.
- Peak process RSS.
- System memory consumption.
- CPU utilization.
- Optional GPU utilization and VRAM usage.

Do not hide all metrics behind a single composite score.

### Reproducibility

Preserve relevant metadata:

- Model identity and file hash.
- Dataset version and hash.
- Benchmark plan.
- System prompt and hash.
- Chat template and hash.
- Inference backend and version.
- Inference parameters.
- Hardware information.
- Operating system and kernel.
- Compiler and build configuration.
- Quantization information.
- Execution timestamps and raw measurements.

Never silently change benchmark behavior without updating its version or documentation.


### Resource Measurement Principles

PFCL specifically targets constrained hardware.

Resource measurements must be trustworthy.

- Distinguish process memory from total system memory.
- Distinguish virtual memory from resident memory.
- Record measurement units.
- Record sampling intervals.
- Record unavailable metrics as unsupported or null.
- Never report unavailable values as zero.
- Document measurement limitations.
- Avoid introducing substantial profiling overhead.

When measuring performance, account for profiling overhead where practical.

Do not compare results from fundamentally different execution modes without identifying those differences.
