# PFCL Runner


References:
- https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp

```
profiler/
├── cpu/
│   ├── linux.c
│   ├── windows.c
│   └── macos.c
│
├── memory/
│   ├── linux.c
│   ├── windows.c
│   └── macos.c
│
└── gpu/
    ├── nvidia.c
    ├── amd.c
    └── intel.c
```