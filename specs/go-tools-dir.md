# BFCL-Bench Go Language Tool Specs

## Go CLI (`cmd/pfcl/`)

The Go CLI is the primary user-facing application.

Responsibilities include:

- Command-line interface.
- Workflow orchestration.
- Calling native executables.
- Dataset and plan management.
- Environment detection and reporting.
- Result validation.
- Score calculation.
- Result analysis.
- Report generation.
- Optional leaderboard submission.

Keep command handlers thin. Put reusable business logic in appropriate `internal/` packages.

## Internal Go Packages (`internal/`)

Each package should have a focused responsibility.

- `validator/`: Validate dataset, plan, environment, and result formats.
- `scorer/`: Calculate benchmark metrics and aggregate scores.
- `analyzer/`: Statistical analysis, comparison, confidence, and sensitivity.
- `report/`: Human-readable reports and export formats.

Do not mix raw inference execution with scoring or report generation.

## Server (`server/`)

The server provides centralized leaderboard functionality.

Potential responsibilities:

- Result submission.
- Submission validation.
- Model and benchmark metadata.
- Leaderboard queries.
- Result comparison.
- Dataset and benchmark version information.

The server must treat client-submitted benchmark results as untrusted.

Do not assume that community-submitted measurements are authentic or independently verified.

## Viewer (`viewer/`)

The viewer presents benchmark results in a user-friendly format.

Priorities:

- Model comparison.
- Accuracy and latency visualization.
- Memory consumption comparison.
- Hardware and backend filtering.
- Quantization comparison.
- System prompt sensitivity.
- Detailed case-level results.
- Reproducibility metadata.

Keep the viewer independent of the native engine.

Use documented JSON formats as the integration boundary.