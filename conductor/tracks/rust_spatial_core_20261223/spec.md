# Spec: Rust-First Spatial Core (`syspop-core`)

## Goal
Consolidate the duplicated `syspop/python/*.py` and `syspop/r/*.R` spatial
microsimulation modules into a single deterministic Rust core (`syspop-core`)
consuming `populate.cohort.v1` and emitting Arrow IPC / Parquet payloads with
versioned JSON Schema 2020-12 manifests for `kairos` and `digitalequity`.

## MoSCoW Requirements

### Must Have
- Consume `populate.cohort.v1` manifests and Arrow IPC/Parquet cohorts without re-implementing IPF weighting or TRS integerization.
- Implement spatial and activity-location assignment (`household`, `school`, `work`, `commute`, `shared_space`, `address`, `diary`) once in Rust (`crates/syspop-core`).
- Emit `schemas/agent_population_v1.schema.json` and `schemas/activity_diary_v1.schema.json` manifests with SHA-256 provenance digests, `epistemic_class: "modelled_scenario"`, and propagated `public_promotion_hold`.
- Enforce two-stage non-destructive retirement: legacy Python and R modules remain intact until Stage A parity receipts pass.

### Should Have
- Thin `pyo3` + `maturin` Python bindings (targeting Python 3.13–3.15) and optional `extendr` R bindings (zero solver logic in wrapper languages).
- Consolidate `poetry.lock`, `pixi.toml`, `renv.lock`, and `env.yml` to `uv.lock` + `Cargo.lock`.
- Align CI with `edithatogo/repository-standards` (`rust-audit.yml` added when `Cargo.toml` lands in Slice 2).

### Could Have
- Offline-first OSM / NZ / AU address-lookup adapters kept as optional crates outside `syspop-core`.

### Won't Have (YAGNI)
- No re-implementation of `populate`'s IPF/weighting/TRS engine inside `Syspop`.
- No direct imports of `kairos`, `innovate`, `dapane`, or `voiage` internals (Arrow/JSON contracts only).
- No `ray` or `pandas` runtime dependency inside `syspop-core`.

## Ecosystem Architecture

```mermaid
flowchart TD
    P["populate (populate.cohort.v1)"] --> S["Syspop (syspop-core)"]
    S -->|"agent_population_v1"| K["kairos (kairo-ecs-arrow)"]
    S -->|"activity_diary_v1"| K
    S -->|"agent_population_v1 + activity_diary_v1"| DE["digitalequity (AU, CARE)"]
    K -->|"event_log_v2"| DE
```

## Contracts
- **`schemas/agent_population_v1.schema.json` (`syspop.agent_population.v1`):**
  Records `upstream_cohort_sha256`, `seed`, `agent_count`, `household_count`,
  `assigned_layers` (`base_pop`, `household`, `school`, `work`, `commute`,
  `shared_space`, `address`), `output_sha256`, `public_promotion_hold`, and
  `arrow_payload_path`.
- **`schemas/activity_diary_v1.schema.json` (`syspop.activity_diary.v1`):**
  Records `upstream_population_sha256`, `seed`, `agent_count`,
  `time_step_minutes`, `horizon_hours`, `output_sha256`, and
  `arrow_payload_path`.
