# PFCL-Bench

**PFCL** — Pure Function Call Leaderboard, a.k.a Potato Function Call Leaderboard, is an open-source benchmarking platform for evaluating small language models (SLMs), particularly their function-calling and tool-use capabilities on resource-constrained hardware.

PFCL helps developers discover which small language models can reliably use tools, how fast they perform, and how much memory they consume.

Whether you're running an LLM on a powerful GPU, an old desktop, a mini PC, or a CPU-only machine with just 4 GB of RAM, PFCL aims to help you find the right model for your hardware and use case.

---

## Why PFCL?

Small language models are becoming increasingly capable. However, choosing the right model for practical applications remains difficult.

A model may look impressive in a general benchmark but struggle with actual function calling. Another model may be highly accurate but require more RAM than your hardware can provide.

Traditional model comparisons often overlook important practical questions:

- Can the model select the correct tool?
- Can it generate valid function arguments?
- Can it recognize when it should not call a tool?
- Can it handle multiple tools or sequential tool execution?
- How sensitive is it to system prompts?
- How does quantization affect its accuracy?
- How much RAM does it actually consume?
- How fast does it generate responses on CPU-only hardware?

PFCL focuses on measuring these capabilities under controlled and reproducible conditions.

### Performance and Resource Metrics

Accuracy is only part of the story.

PFCL also measures:

| Metric | Description |
|---|---|
| Model Load Time | Time required to load the model |
| Time to First Token (TTFT) | Time before the first generated token |
| Generation Speed | Generated tokens per second |
| Total Latency | Total execution time |
| Input Tokens | Number of prompt tokens |
| Output Tokens | Number of generated tokens |
| Peak RSS | Peak resident memory used by the process |
| System Memory | Overall system memory consumption |
| CPU Utilization | CPU usage during inference |
| GPU Utilization | GPU usage when supported |
| VRAM Usage | GPU memory consumption when supported |

We do not hide these measurements behind a single score. Individual metrics remain visible so developers can make decisions based on their actual requirements.

---

## Designed for Potato Hardware 🥔

PFCL is particularly interested in models that can run on modest hardware.

Examples include:

- Old desktop computers.
- CPU-only servers.
- Mini PCs.
- Low-memory Linux machines.
- Home labs.
- Edge devices.
- Systems with 4 GB RAM or less.

We want to answer a practical question:

**What is the smallest and most efficient model that can reliably call tools on my hardware?**

Resource constraints are part of the benchmark, not an afterthought.

---

## How It Works

PFCL is designed around a local-first benchmarking workflow.

```text
                  ┌──────────────────────┐
                  │     GGUF Model       │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │    GGUF Inspector    │
                  │                      │
                  │  Architecture        │
                  │  Quantization        │
                  │  Tokenizer           │
                  │  Chat Template       │
                  │  Metadata            │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │   Benchmark Plan     │
                  │                      │
                  │  Dataset             │
                  │  System Prompt       │
                  │  Tool Definitions    │
                  │  Inference Settings  │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │    Benchmark Runner  │
                  │                      │
                  │  Model Inference     │
                  │  Tool Call Parsing   │
                  │  Mock Tool Execution │
                  │  Resource Profiling  │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │    Raw Results       │
                  │                      │
                  │  Token Traces        │
                  │  Timing              │
                  │  Memory              │
                  │  Tool Calls          │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Validation & Scoring │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Reports & Leaderboard│
                  └──────────────────────┘
```

### 1. Inspect the model

PFCL inspects GGUF metadata without loading model weights into inference memory.

It identifies model architecture, tensor information, quantization, tokenizer metadata, chat templates, and other available configuration details.

Static inspection can identify useful clues, but it does not prove actual runtime capabilities.

### 2. Configure a benchmark

A benchmark plan defines the dataset, system prompt, tool definitions, inference settings, and execution configuration.

This allows controlled experiments with different configurations.

### 3. Run the benchmark

The benchmark runner executes test cases against the selected model and inference backend.

Tool execution uses deterministic mock tools rather than arbitrary generated code or uncontrolled external services.

### 4. Validate and score

PFCL evaluates the generated tool calls against expected results.

Raw execution evidence is preserved separately from validation results and derived scores.

### 5. Compare results

Results can be analyzed locally and eventually submitted to the community leaderboard.

---

## Development Status

<badge color="warning">Early development</badge>

PFCL is under active development. The architecture and specifications are being established before expanding into the full benchmarking platform.

| Component | Status |
|---|---|
| Project architecture | In development |
| GGUF Inspector | Available (`pfcl-inspect`) |
| GGUF hash generation and verification | Available (`pfcl-hash`) |
| Benchmark dataset specification | Planned |
| Native benchmark runner | Planned |
| Tool-call validation | Planned |
| Resource profiler | Planned |
| Go CLI | Planned |
| Scoring and analysis | Planned |
| Local report viewer | Planned |
| Central leaderboard | Planned |

Features listed as planned are not necessarily available yet.

---

## Getting Started

### Requirements

Development environment:

- Git.
- CMake 3.20 or newer.
- Ninja.
- Clang or GCC.
- C17 compiler support.
- C++ compiler for llama.cpp.
- Go (version to be specified as the CLI implementation matures).

### Clone the repository

```bash
git clone --recurse-submodules https://github.com/ndunks/pfcl-bench.git
cd pfcl-bench
```

If you already cloned without submodules:

```bash
git submodule update --init --recursive
```

### Build the native components

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --parallel
```

Run the GGUF inspector without loading model weights into inference memory:

```bash
./build/pfcl-inspect models/model.gguf
./build/pfcl-inspect models/model.gguf --format json
./build/pfcl-inspect models/model.gguf --tensors --tokenizer --template --capabilities
./build/pfcl-inspect models/model.gguf --outfile model-info.json
```

See [docs/gguf-inspection-schema.md](docs/gguf-inspection-schema.md) for output semantics, integrity limitations, option combinations, and the versioned JSON schema.

Generate tensor and model hashes, export structured results, or verify them against a manifest:

```bash
./build/pfcl-hash models/model.gguf --sha256
./build/pfcl-hash models/model.gguf --all --no-layer --format json
./build/pfcl-hash models/model.gguf --sha256 --outfile model-hash.json
./build/pfcl-hash models/model.gguf --check model-manifest.txt --outfile verification.json
```

`--format` accepts `pretty` or `json`, and `--outfile` writes to a file instead of stdout. As with `pfcl-inspect`, a `.json` output filename selects JSON unless `--format` is explicit. The PFCL CLI uses the pinned llama.cpp GGUF and hash libraries while keeping its argument parsing and JSON schema under PFCL control.

Run tests (a small real GGUF fixture is generated through the GGML writer):

```bash
ctest --test-dir build --output-on-failure
```

To additionally inspect a local model during tests, set `PFCL_MODEL` while configuring. AddressSanitizer and UndefinedBehaviorSanitizer are available with `-DPFCL_SANITIZERS=ON` in a separate build directory.

> Note: The project is in early development. Components described as planned in this README are not currently implemented.

---

## Design Philosophy

PFCL is not intended to rank models based only on parameter count, model size, or generation speed.

A useful model is one that performs its intended task reliably within the resources available.

A 0.5B model that reliably calls tools on a 4 GB machine may be more useful for a particular application than a much larger model that cannot run on that hardware.

We want to make those trade-offs measurable.

**Measure what actually happens. Preserve the evidence. Let the potato compete.**

---

## License

The project license has not yet been finalized.

Third-party dependencies, including llama.cpp, retain their respective licenses. The final project license and dependency notices should be documented before the first public release.

---
