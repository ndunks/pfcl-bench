# Technology Stack

| Component | Technology | Responsibility |
|---|---|---|
| Native engine | C17 | Model inspection, inference, profiling |
| Inference dependency | llama.cpp / GGML | GGUF, tokenization, model inference |
| Build system | CMake | Native compilation |
| Build generator | Ninja | Fast and reproducible builds |
| CLI and orchestration | Go | Commands, workflows, validation |
| Backend API | Go | Leaderboard and result ingestion |
| Frontend | HTML, CSS, JavaScript | Result visualization |
| Data interchange | JSON / JSONL | Datasets, plans, results |
| Documentation | Markdown | Specifications and engineering docs |


## Architectural Boundaries

Keep the project modular and avoid tightly coupling unrelated components.
