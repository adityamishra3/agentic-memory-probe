# Provenance

Vendored from https://github.com/ZexueHe/MemoryArena on 2026-07-16.
Paper: MemoryArena: Benchmarking Agent Memory in Interdependent Multi-Session
Agentic Tasks (arXiv:2602.16313).

This is an unmodified copy of the upstream source at the above date, used as
a fixed chassis for the write-strategy/retrieval-method ablation described in
`docs/001-initial-spec.md`. Our own additions live under `src/adapters/` and
`src/write_strategies/` in the repo root, not inside this directory. If
upstream MemoryArena is updated, re-copy deliberately and update this file's
date — do not hand-edit files in this directory except via the registration
shim in `src/adapters/register.py`, which patches `MEMORY_FACTORIES` at
runtime without touching vendored source.
