//! Contract-first spatial & activity-location builder consuming `populate.cohort.v1`.

use std::collections::{BTreeMap, BTreeSet};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::debug;

pub const SCHEMA_VERSION: u32 = 1;
pub const EPISTEMIC_CLASS: &str = "modelled_scenario";
pub const SILVER_LAYER: &str = "silver";
pub const GOLD_LAYER: &str = "gold";

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CohortStratum {
    pub stratum_id: String,
    pub area_id: String,
    pub age_group: String,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CohortInput {
    pub upstream_cohort_sha256: String,
    #[serde(default)]
    pub public_promotion_hold: bool,
    pub strata: Vec<CohortStratum>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Facility {
    pub facility_id: String,
    /// One of `"school"`, `"work"`, or `"shared_space"`.
    pub kind: String,
    pub area_id: String,
    pub capacity: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
pub struct SyntheticAgent {
    pub agent_id: u64,
    pub area_id: String,
    pub age_group: String,
    pub household_id: String,
    pub school_id: Option<String>,
    pub workplace_id: Option<String>,
    pub shared_space_id: Option<String>,
    pub address_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AgentPopulationManifest {
    pub schema_version: u32,
    pub medallion_layer: String,
    pub epistemic_class: String,
    pub upstream_cohort_sha256: String,
    pub seed: u64,
    pub agent_count: u64,
    pub household_count: u64,
    pub assigned_layers: Vec<String>,
    pub output_sha256: String,
    pub public_promotion_hold: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
pub struct DiarySlot {
    pub agent_id: u64,
    pub step: u32,
    pub location_kind: String,
    pub location_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ActivityDiaryManifest {
    pub schema_version: u32,
    pub medallion_layer: String,
    pub epistemic_class: String,
    pub upstream_population_sha256: String,
    pub seed: u64,
    pub agent_count: u64,
    pub time_step_minutes: u32,
    pub horizon_hours: f64,
    pub output_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, PartialOrd, Ord)]
pub struct GraphNode {
    pub node_id: String,
    pub node_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct GraphEdge {
    pub src: String,
    pub dst: String,
    pub edge_type: String,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GraphProjectionResult {
    pub schema_version: u32,
    pub medallion_layer: String,
    pub epistemic_class: String,
    pub upstream_population_sha256: String,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub suppressed_excluded: bool,
    pub public_promotion_hold: bool,
    pub graphrag_index_eligible: bool,
    pub output_sha256: String,
}

#[derive(Debug, Error)]
pub enum SyspopError {
    #[error("cohort strata must be non-empty")]
    EmptyCohort,
    #[error("invalid household_size {0}; must be >= 1")]
    InvalidHouseholdSize(usize),
    #[error("invalid diary parameters: time_step_minutes must be >= 1 and horizon_hours > 0")]
    InvalidDiaryParams,
    #[error("agents must be non-empty")]
    EmptyAgents,
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

// Keep the existing global facility choice semantics, but remove exhausted
// candidates. Capacity is a count of assigned synthetic agents, not a diary
// occupancy or real-world service demand estimate.
fn assign_facility(
    candidates: &mut Vec<(&Facility, usize)>,
    rng: &mut ChaCha8Rng,
) -> Option<String> {
    if candidates.is_empty() {
        return None;
    }
    let index = rng.random_range(0..candidates.len());
    let (facility, remaining) = &mut candidates[index];
    let id = facility.facility_id.clone();
    *remaining -= 1;
    if *remaining == 0 {
        candidates.remove(index);
    }
    Some(id)
}

/// Deterministically assign households, schools, workplaces, shared spaces, and synthetic addresses.
pub fn build_agent_population(
    input: &CohortInput,
    facilities: &[Facility],
    household_size: usize,
    seed: u64,
) -> Result<(Vec<SyntheticAgent>, AgentPopulationManifest), SyspopError> {
    if input.strata.is_empty() {
        return Err(SyspopError::EmptyCohort);
    }
    if household_size == 0 {
        return Err(SyspopError::InvalidHouseholdSize(household_size));
    }

    let mut schools: Vec<_> = facilities
        .iter()
        .filter(|f| f.kind == "school" && f.capacity > 0)
        .map(|f| (f, f.capacity))
        .collect();
    let mut works: Vec<_> = facilities
        .iter()
        .filter(|f| f.kind == "work" && f.capacity > 0)
        .map(|f| (f, f.capacity))
        .collect();
    let mut shared: Vec<_> = facilities
        .iter()
        .filter(|f| f.kind == "shared_space" && f.capacity > 0)
        .map(|f| (f, f.capacity))
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut agents = Vec::new();
    let mut household_ids = BTreeSet::new();
    let mut next_id = 0u64;
    let mut area_counts: BTreeMap<&str, u64> = BTreeMap::new();

    for stratum in &input.strata {
        let area_count = area_counts.entry(stratum.area_id.as_str()).or_default();
        for _ in 0..stratum.count {
            let hh_idx = *area_count / household_size as u64;
            *area_count += 1;
            let household_id = format!("hh:{}:{hh_idx}", stratum.area_id);
            let address_id = format!("addr:{}:{hh_idx}", stratum.area_id);
            household_ids.insert(household_id.clone());

            let school_id = if stratum.age_group == "child" {
                assign_facility(&mut schools, &mut rng)
            } else {
                None
            };
            let workplace_id = if stratum.age_group == "adult" {
                assign_facility(&mut works, &mut rng)
            } else {
                None
            };
            let shared_space_id = assign_facility(&mut shared, &mut rng);

            agents.push(SyntheticAgent {
                agent_id: next_id,
                area_id: stratum.area_id.clone(),
                age_group: stratum.age_group.clone(),
                household_id,
                school_id,
                workplace_id,
                shared_space_id,
                address_id,
            });
            next_id += 1;
        }
    }

    if agents.is_empty() {
        return Err(SyspopError::EmptyAgents);
    }

    let output_sha256 = sha256_hex(&serde_json::to_vec(&agents)?);
    debug!(
        agent_count = agents.len(),
        households = household_ids.len(),
        "agent population built"
    );
    let manifest = AgentPopulationManifest {
        schema_version: SCHEMA_VERSION,
        medallion_layer: SILVER_LAYER.to_string(),
        epistemic_class: EPISTEMIC_CLASS.to_string(),
        upstream_cohort_sha256: input.upstream_cohort_sha256.clone(),
        seed,
        agent_count: agents.len() as u64,
        household_count: household_ids.len() as u64,
        assigned_layers: vec![
            "base_pop".into(),
            "household".into(),
            "school".into(),
            "work".into(),
            "shared_space".into(),
            "address".into(),
        ],
        output_sha256,
        public_promotion_hold: input.public_promotion_hold,
    };
    Ok((agents, manifest))
}

/// Build a deterministic synthetic activity diary across `horizon_hours`.
pub fn build_activity_diary(
    agents: &[SyntheticAgent],
    population_sha256: &str,
    seed: u64,
    time_step_minutes: u32,
    horizon_hours: f64,
) -> Result<(Vec<DiarySlot>, ActivityDiaryManifest), SyspopError> {
    if agents.is_empty() {
        return Err(SyspopError::EmptyAgents);
    }
    if time_step_minutes == 0 || !horizon_hours.is_finite() || horizon_hours <= 0.0 {
        return Err(SyspopError::InvalidDiaryParams);
    }

    let steps = ((horizon_hours * 60.0) / f64::from(time_step_minutes)).ceil() as u32;
    let mut slots = Vec::with_capacity(agents.len() * steps as usize);
    for agent in agents {
        for step in 0..steps {
            let phase = (step + (agent.agent_id as u32 % 3)) % 3;
            let (kind, loc_id) = match phase {
                1 => {
                    if let Some(s) = &agent.school_id {
                        ("school", s.as_str())
                    } else if let Some(w) = &agent.workplace_id {
                        ("work", w.as_str())
                    } else {
                        ("home", agent.household_id.as_str())
                    }
                }
                2 => {
                    if let Some(sp) = &agent.shared_space_id {
                        ("shared_space", sp.as_str())
                    } else {
                        ("home", agent.household_id.as_str())
                    }
                }
                _ => ("home", agent.household_id.as_str()),
            };
            slots.push(DiarySlot {
                agent_id: agent.agent_id,
                step,
                location_kind: kind.to_string(),
                location_id: loc_id.to_string(),
            });
        }
    }

    let output_sha256 = sha256_hex(&serde_json::to_vec(&slots)?);
    debug!(slots = slots.len(), steps, "activity diary built");
    let manifest = ActivityDiaryManifest {
        schema_version: SCHEMA_VERSION,
        medallion_layer: SILVER_LAYER.to_string(),
        epistemic_class: EPISTEMIC_CLASS.to_string(),
        upstream_population_sha256: population_sha256.to_string(),
        seed,
        agent_count: agents.len() as u64,
        time_step_minutes,
        horizon_hours,
        output_sha256,
    };
    Ok((slots, manifest))
}

/// Project agents into a deterministic graph enforcing suppression & GraphRAG eligibility gates.
///
/// - Suppressed areas are always excluded (`suppressed_excluded = true`).
/// - Unit-record projections (`aggregate_only = false`) are `silver` and hard-force
///   `graphrag_index_eligible = false`.
/// - Aggregate projections (`aggregate_only = true`) emit zero unit-record agent nodes,
///   are `gold`, and are eligible only when `!public_promotion_hold`.
pub fn project_graph(
    agents: &[SyntheticAgent],
    population_sha256: &str,
    public_promotion_hold: bool,
    aggregate_only: bool,
    suppressed_area_ids: &BTreeSet<String>,
) -> Result<GraphProjectionResult, SyspopError> {
    let mut node_set = BTreeSet::new();
    let mut edges = Vec::new();

    if aggregate_only {
        let mut counts: BTreeMap<(String, String), f64> = BTreeMap::new();
        for agent in agents {
            if suppressed_area_ids.contains(&agent.area_id) {
                continue;
            }
            let src = format!("area:{}", agent.area_id);
            node_set.insert(GraphNode {
                node_id: src.clone(),
                node_type: "area".into(),
            });
            for (kind, opt_id) in [
                ("school", agent.school_id.as_deref()),
                ("work", agent.workplace_id.as_deref()),
                ("shared_space", agent.shared_space_id.as_deref()),
            ] {
                if let Some(fid) = opt_id {
                    node_set.insert(GraphNode {
                        node_id: fid.to_string(),
                        node_type: kind.to_string(),
                    });
                    *counts.entry((src.clone(), fid.to_string())).or_insert(0.0) += 1.0;
                }
            }
        }
        for ((src, dst), weight) in counts {
            edges.push(GraphEdge {
                src,
                dst,
                edge_type: "aggregate_flow".into(),
                weight,
            });
        }
    } else {
        for agent in agents {
            if suppressed_area_ids.contains(&agent.area_id) {
                continue;
            }
            let aid = format!("agent:{}", agent.agent_id);
            node_set.insert(GraphNode {
                node_id: aid.clone(),
                node_type: "agent".into(),
            });
            node_set.insert(GraphNode {
                node_id: agent.household_id.clone(),
                node_type: "household".into(),
            });
            edges.push(GraphEdge {
                src: aid.clone(),
                dst: agent.household_id.clone(),
                edge_type: "resides_in".into(),
                weight: 1.0,
            });
            for (edge_type, node_type, opt_id) in [
                ("attends", "school", agent.school_id.as_deref()),
                ("works_at", "workplace", agent.workplace_id.as_deref()),
                ("visits", "shared_space", agent.shared_space_id.as_deref()),
            ] {
                if let Some(fid) = opt_id {
                    node_set.insert(GraphNode {
                        node_id: fid.to_string(),
                        node_type: node_type.to_string(),
                    });
                    edges.push(GraphEdge {
                        src: aid.clone(),
                        dst: fid.to_string(),
                        edge_type: edge_type.to_string(),
                        weight: 1.0,
                    });
                }
            }
        }
    }

    let nodes: Vec<GraphNode> = node_set.into_iter().collect();
    let output_sha256 = sha256_hex(&serde_json::to_vec(&(&nodes, &edges))?);
    let medallion_layer = if aggregate_only {
        GOLD_LAYER
    } else {
        SILVER_LAYER
    };
    let graphrag_index_eligible = aggregate_only && !public_promotion_hold;
    debug!(
        nodes = nodes.len(),
        edges = edges.len(),
        medallion_layer,
        graphrag_index_eligible,
        "graph projection built"
    );

    Ok(GraphProjectionResult {
        schema_version: SCHEMA_VERSION,
        medallion_layer: medallion_layer.to_string(),
        epistemic_class: EPISTEMIC_CLASS.to_string(),
        upstream_population_sha256: population_sha256.to_string(),
        nodes,
        edges,
        suppressed_excluded: true,
        public_promotion_hold,
        graphrag_index_eligible,
        output_sha256,
    })
}

/// Export a deterministic W3C PROV-O JSON-LD provenance document for `projection`.
pub fn export_provenance_jsonld(projection: &GraphProjectionResult) -> Result<String, SyspopError> {
    let doc = serde_json::json!({
        "@context": {
            "prov": "http://www.w3.org/ns/prov#",
            "syspop": "https://github.com/edithatogo/Syspop#"
        },
        "@id": format!("urn:sha256:{}", projection.output_sha256),
        "@type": "prov:Entity",
        "prov:wasDerivedFrom": {
            "@id": format!("urn:sha256:{}", projection.upstream_population_sha256)
        },
        "syspop:schemaVersion": projection.schema_version,
        "syspop:medallionLayer": projection.medallion_layer,
        "syspop:epistemicClass": projection.epistemic_class,
        "syspop:suppressedExcluded": projection.suppressed_excluded,
        "syspop:publicPromotionHold": projection.public_promotion_hold,
        "syspop:graphragIndexEligible": projection.graphrag_index_eligible
    });
    Ok(serde_json::to_string_pretty(&doc)?)
}

/// Build deterministic step-indexed aggregate occupancy edges excluding suppressed areas.
///
/// Never emits unit-record `agent:` IDs.
pub fn project_time_varying_contact_graph(
    diary: &[DiarySlot],
    agents: &[SyntheticAgent],
    suppressed_area_ids: &BTreeSet<String>,
) -> Vec<(u32, GraphEdge)> {
    let agent_area: BTreeMap<u64, &str> = agents
        .iter()
        .map(|a| (a.agent_id, a.area_id.as_str()))
        .collect();
    let mut counts: BTreeMap<(u32, String, String), f64> = BTreeMap::new();
    for slot in diary {
        let Some(&area_id) = agent_area.get(&slot.agent_id) else {
            continue;
        };
        if suppressed_area_ids.contains(area_id) {
            continue;
        }
        let src = format!("area:{area_id}");
        *counts
            .entry((slot.step, src, slot.location_id.clone()))
            .or_insert(0.0) += 1.0;
    }
    counts
        .into_iter()
        .map(|((step, src, dst), weight)| {
            (
                step,
                GraphEdge {
                    src,
                    dst,
                    edge_type: "step_occupancy".into(),
                    weight,
                },
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cohort(hold: bool) -> (CohortInput, Vec<Facility>) {
        let input = CohortInput {
            upstream_cohort_sha256: "a".repeat(64),
            public_promotion_hold: hold,
            strata: vec![
                CohortStratum {
                    stratum_id: "s1".into(),
                    area_id: "SA2-1".into(),
                    age_group: "child".into(),
                    count: 3,
                },
                CohortStratum {
                    stratum_id: "s2".into(),
                    area_id: "SA2-2".into(),
                    age_group: "adult".into(),
                    count: 2,
                },
            ],
        };
        let facilities = vec![
            Facility {
                facility_id: "sch-1".into(),
                kind: "school".into(),
                area_id: "SA2-1".into(),
                capacity: 50,
            },
            Facility {
                facility_id: "work-1".into(),
                kind: "work".into(),
                area_id: "SA2-2".into(),
                capacity: 50,
            },
            Facility {
                facility_id: "sp-1".into(),
                kind: "shared_space".into(),
                area_id: "SA2-1".into(),
                capacity: 100,
            },
        ];
        (input, facilities)
    }

    #[test]
    fn population_is_deterministic_and_propagates_manifest() {
        let (input, fac) = sample_cohort(false);
        let (a1, m1) = build_agent_population(&input, &fac, 2, 7).unwrap();
        let (a2, m2) = build_agent_population(&input, &fac, 2, 7).unwrap();
        assert_eq!(a1, a2);
        assert_eq!(m1.output_sha256, m2.output_sha256);
        assert_eq!(m1.medallion_layer, "silver");
        assert_eq!(m1.agent_count, 5);
    }

    #[test]
    fn activity_diary_generates_expected_slots() {
        let (input, fac) = sample_cohort(false);
        let (agents, manifest) = build_agent_population(&input, &fac, 2, 7).unwrap();
        let (slots, dm) =
            build_activity_diary(&agents, &manifest.output_sha256, 7, 60, 3.0).unwrap();
        assert_eq!(slots.len(), 15);
        assert_eq!(dm.medallion_layer, "silver");
    }

    #[test]
    fn unit_record_graph_forces_graphrag_ineligible() {
        let (input, fac) = sample_cohort(false);
        let (agents, manifest) = build_agent_population(&input, &fac, 2, 7).unwrap();
        let gp = project_graph(
            &agents,
            &manifest.output_sha256,
            false,
            false,
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(gp.medallion_layer, "silver");
        assert!(!gp.graphrag_index_eligible);
        assert!(gp.nodes.iter().any(|n| n.node_type == "agent"));
    }

    #[test]
    fn aggregate_cleared_graph_excludes_suppressed_and_allows_graphrag() {
        let (input, fac) = sample_cohort(false);
        let (agents, manifest) = build_agent_population(&input, &fac, 2, 7).unwrap();
        let suppressed = BTreeSet::from(["SA2-2".to_string()]);
        let gp = project_graph(&agents, &manifest.output_sha256, false, true, &suppressed).unwrap();
        assert_eq!(gp.medallion_layer, "gold");
        assert!(gp.graphrag_index_eligible);
        assert!(gp.suppressed_excluded);
        assert!(!gp.nodes.iter().any(|n| n.node_type == "agent"));
        assert!(!gp.nodes.iter().any(|n| n.node_id == "area:SA2-2"));
    }

    #[test]
    fn hold_blocks_graphrag_even_for_aggregate_graph() {
        let (input, fac) = sample_cohort(true);
        let (agents, manifest) = build_agent_population(&input, &fac, 2, 7).unwrap();
        let gp = project_graph(
            &agents,
            &manifest.output_sha256,
            true,
            true,
            &BTreeSet::new(),
        )
        .unwrap();
        assert!(!gp.graphrag_index_eligible);
        assert!(gp.public_promotion_hold);
    }

    #[test]
    fn provenance_jsonld_emits_valid_prov_o_graph() {
        let (input, fac) = sample_cohort(false);
        let (agents, manifest) = build_agent_population(&input, &fac, 2, 7).unwrap();
        let gp = project_graph(
            &agents,
            &manifest.output_sha256,
            false,
            true,
            &BTreeSet::new(),
        )
        .unwrap();
        let raw = export_provenance_jsonld(&gp).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["@context"]["prov"], "http://www.w3.org/ns/prov#");
        assert_eq!(
            parsed["prov:wasDerivedFrom"]["@id"],
            format!("urn:sha256:{}", manifest.output_sha256)
        );
        assert_eq!(parsed["syspop:graphragIndexEligible"], true);
    }

    #[test]
    fn time_varying_contact_graph_excludes_suppressed_areas() {
        let (input, fac) = sample_cohort(false);
        let (agents, manifest) = build_agent_population(&input, &fac, 2, 7).unwrap();
        let (diary, _) =
            build_activity_diary(&agents, &manifest.output_sha256, 7, 60, 3.0).unwrap();
        let suppressed = BTreeSet::from(["SA2-2".to_string()]);
        let edges = project_time_varying_contact_graph(&diary, &agents, &suppressed);
        assert!(!edges.is_empty());
        assert!(edges.iter().all(|(_, e)| !e.src.starts_with("agent:")));
        assert!(edges.iter().all(|(_, e)| e.src != "area:SA2-2"));
    }
}
