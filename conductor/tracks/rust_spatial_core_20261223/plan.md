# Plan: Rust-First Spatial Core (`syspop-core`)

- [x] **Slice 1 — Conductor, Schemas & Standards Alignment:**
  - [x] Add Conductor registry and `rust_spatial_core_20261223` (`spec.md`
    with MoSCoW + Mermaid, `plan.md`, `index.md`, `metadata.json`).
  - [x] Add `schemas/agent_population_v1.schema.json`,
    `schemas/activity_diary_v1.schema.json` (`medallion_layer: "silver"`),
    and `schemas/graph_projection_v1.schema.json` (JSON Schema 2020-12).
  - [x] Add `.github/repository-standards.json` pinned to
    `7fdc028fc3e12e399f9c59fcc263500595c1fc22`.
- [x] **Slice 2 — `crates/syspop-core`:**
  - [x] Scaffold Cargo workspace with `crates/syspop-core` and wire
    `rust-audit.yml` in `.github/workflows/rust-maintenance.yml`.
  - [x] Implement `household`, `school`, `work`, `shared_space`, `address`,
    `diary`, and `graph_projection_v1` with enforced `graphrag_index_eligible`
    CARE/privacy gate.
- [ ] **Slice 3 — Thin Bindings & Stage A Parity:**
  - [x] Add thin `pyo3`/`maturin` Python bindings (`crates/syspop-python`, JSON
    transport only).
  - [ ] Add optional `extendr` R bindings and Arrow C Data Interface
    (`arrow-ffi`) interop.
  - [ ] Record passing Stage A parity receipts against legacy
    `syspop/python/*.py` and `syspop/r/*.R`.
- [ ] **Slice 4 — Stage B Retirement, Environment Consolidation & Frontier:**
  - [ ] Retire duplicated Python/R solver logic after Stage A parity passes.
  - [ ] Consolidate `poetry`/`pixi`/`renv`/`env.yml` to `uv` + `Cargo.lock`.
  - [ ] Advance IPU household-person coupling, longitudinal lifecourse /
    disaster displacement, and time-varying multi-layer contact graphs.
