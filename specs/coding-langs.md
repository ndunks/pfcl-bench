# Language-Specific Standards

### C17

Use C17 for PFCL native code.

Requirements:

- Use explicit types from `<stdint.h>` where appropriate.
- Check allocation results.
- Check arithmetic overflow.
- Avoid unsafe string handling.
- Define clear ownership of allocated resources.
- Handle errors explicitly.
- Keep functions focused.
- Minimize global mutable state.
- Avoid unnecessary macros.
- Use `const` where appropriate.
- Avoid undefined behavior.
- Do not assume platform-specific behavior without documenting it.

Prefer:

- `size_t` for memory sizes and array lengths.
- `uint64_t` for large counters and byte quantities.
- `int64_t` for signed values where appropriate.
- Explicit error types or status codes.

All resource acquisition must have a corresponding cleanup path.

Never silently ignore errors that can affect benchmark correctness.

### Go

Follow idiomatic Go conventions.

Requirements:

- Run `gofmt`.
- Use meaningful package names.
- Keep exported APIs documented.
- Wrap errors with useful context.
- Avoid unnecessary interfaces.
- Use context cancellation for long-running operations.
- Avoid global mutable state.
- Keep packages focused.
- Prefer standard library functionality.
- Validate external JSON data.

Do not place reusable application logic inside `main` or command handlers.

### JavaScript

For viewer code:

- Prefer modern vanilla JavaScript unless a framework is justified.
- Avoid unnecessary build tooling.
- Separate data processing from rendering.
- Handle missing and invalid data gracefully.
- Avoid embedding business logic directly into visualization components.
- Do not trust remote or user-submitted result data.
