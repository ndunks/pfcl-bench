# PFCL-Bench

Pure Function Call Leaderboard Benchmark Tools

## Project Overview

The project aims to help developers answer questions such as:

- Which small language models can reliably call tools?
- Which models work best on CPU-only systems?
- Can a model run within a 4 GB RAM limit?
- How does quantization affect function-calling accuracy?
- How sensitive is a model to system prompts?
- Which inference backend provides the best performance?
- What is the trade-off between accuracy, latency, and resource consumption?

The project prioritizes reproducible measurements, transparent results, and practical comparisons.

### Core principles

1. **Accuracy over marketing claims:** Measure actual model behavior rather than relying on model descriptions.
2. **Resource awareness:** Memory consumption, CPU utilization, and inference speed are first-class benchmark metrics.
3. **Reproducibility:** Every result must preserve enough metadata to reproduce the experiment.
4. **Transparency:** Keep raw execution evidence separate from derived scores.
5. **Extensibility:** Support different models, backends, protocols, and hardware.
6. **Open source:** Prefer open-source dependencies and portable implementations.

## Repository Architecture

The repository is organized as a monorepo.

```text
pfcl-bench/
├── third_party/
│   └── llama.cpp/             # Pinned upstream inference dependency
│
├── core/                      # Native benchmark engine
│   ├── include/pfcl/          # Public C headers
│   └── src/                   # C implementation
│
├── models/                    # Default GGUF models dir
│
├── datasets/                  # Benchmark datasets and manifests
│
├── specs/                     # Versioned data format specifications
│
├── docs/                      # Project documentation
│
├── tests/                     # Cross-component tests, if needed
│
├── CMakeLists.txt             # Native build configuration
├── go.mod                     # Go module
└── AGENTS.md                  # Global agent instructions
```

This structure may evolve. Preserve clear separation of responsibilities when making changes.

## General Dependency Policy

- Prefer standard libraries.
- Prefer small, maintained dependencies.
- Avoid dependencies that duplicate existing functionality.
- Do not introduce a dependency solely for convenience when a small, maintainable implementation is sufficient.
- Document significant third-party dependencies and why they are needed.
- Pin external dependencies to stable versions or commits where practical.

### llama.cpp

`third_party/llama.cpp` is an upstream dependency.

Rules:

1. Do not modify upstream source code unless absolutely necessary.
2. Keep the submodule pinned to a specific commit.
3. Document any local patches.
4. Use public APIs where possible.
5. Inspect the actual checked-out headers before using an API.
6. Do not assume APIs or CMake options from a different llama.cpp version.
7. Keep PFCL-specific functionality outside the upstream dependency.

## Build and Development Workflow

Before modifying code:

1. Read the relevant source files.
2. Read relevant documentation and specifications.
3. Inspect existing interfaces.
4. Understand dependency versions.
5. Identify affected components.

After modifications:

1. Format source code.
2. Build affected components.
3. Run relevant tests.
4. Check warnings and errors.
5. Inspect the diff.
6. Update documentation when behavior or interfaces change.

## Documentation

Keep documentation aligned with implementation.

Do not describe planned functionality as implemented functionality.
