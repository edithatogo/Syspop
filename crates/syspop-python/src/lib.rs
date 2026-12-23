//! Thin transport-only PyO3 bindings for `syspop-core` (zero solver logic).

use std::collections::BTreeSet;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use syspop_core::{
    build_activity_diary, build_agent_population, export_provenance_jsonld, project_graph,
    project_time_varying_contact_graph, CohortInput, DiarySlot, Facility, GraphProjectionResult,
    SyntheticAgent,
};

fn py_err(err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyfunction]
fn build_agent_population_json(
    input_json: &str,
    facilities_json: &str,
    household_size: usize,
    seed: u64,
) -> PyResult<String> {
    let input: CohortInput = serde_json::from_str(input_json).map_err(py_err)?;
    let facilities: Vec<Facility> = serde_json::from_str(facilities_json).map_err(py_err)?;
    let (agents, manifest) =
        build_agent_population(&input, &facilities, household_size, seed).map_err(py_err)?;
    serde_json::to_string(&serde_json::json!({
        "agents": agents,
        "manifest": manifest
    }))
    .map_err(py_err)
}

#[pyfunction]
fn build_activity_diary_json(
    agents_json: &str,
    population_sha256: &str,
    seed: u64,
    time_step_minutes: u32,
    horizon_hours: f64,
) -> PyResult<String> {
    let agents: Vec<SyntheticAgent> = serde_json::from_str(agents_json).map_err(py_err)?;
    let (slots, manifest) = build_activity_diary(
        &agents,
        population_sha256,
        seed,
        time_step_minutes,
        horizon_hours,
    )
    .map_err(py_err)?;
    serde_json::to_string(&serde_json::json!({
        "slots": slots,
        "manifest": manifest
    }))
    .map_err(py_err)
}

#[pyfunction]
fn project_graph_json(
    agents_json: &str,
    population_sha256: &str,
    public_promotion_hold: bool,
    aggregate_only: bool,
    suppressed_area_ids_json: &str,
) -> PyResult<String> {
    let agents: Vec<SyntheticAgent> = serde_json::from_str(agents_json).map_err(py_err)?;
    let suppressed: BTreeSet<String> =
        serde_json::from_str(suppressed_area_ids_json).map_err(py_err)?;
    let projection = project_graph(
        &agents,
        population_sha256,
        public_promotion_hold,
        aggregate_only,
        &suppressed,
    )
    .map_err(py_err)?;
    serde_json::to_string(&projection).map_err(py_err)
}

#[pyfunction]
fn export_provenance_jsonld_json(projection_json: &str) -> PyResult<String> {
    let projection: GraphProjectionResult =
        serde_json::from_str(projection_json).map_err(py_err)?;
    export_provenance_jsonld(&projection).map_err(py_err)
}

#[pyfunction]
fn project_time_varying_contact_graph_json(
    diary_json: &str,
    agents_json: &str,
    suppressed_area_ids_json: &str,
) -> PyResult<String> {
    let diary: Vec<DiarySlot> = serde_json::from_str(diary_json).map_err(py_err)?;
    let agents: Vec<SyntheticAgent> = serde_json::from_str(agents_json).map_err(py_err)?;
    let suppressed: BTreeSet<String> =
        serde_json::from_str(suppressed_area_ids_json).map_err(py_err)?;
    let edges = project_time_varying_contact_graph(&diary, &agents, &suppressed);
    serde_json::to_string(&edges).map_err(py_err)
}

#[pymodule]
fn _syspop_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_agent_population_json, m)?)?;
    m.add_function(wrap_pyfunction!(build_activity_diary_json, m)?)?;
    m.add_function(wrap_pyfunction!(project_graph_json, m)?)?;
    m.add_function(wrap_pyfunction!(export_provenance_jsonld_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        project_time_varying_contact_graph_json,
        m
    )?)?;
    Ok(())
}
