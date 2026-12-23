//! Stage A consumer witnesses: hand-computed synthetic cohort, no empirical rows.
//! Producer fixture: area A child=3 adult=1, area B child=1 adult=3.
use std::collections::{BTreeMap, BTreeSet};
use syspop_core::*;

fn input() -> CohortInput {
    CohortInput {
        upstream_cohort_sha256: "a".repeat(64), // Fixture identity, not a verified payload.
        public_promotion_hold: true,
        strata: [
            ("A", "child", 3),
            ("A", "adult", 1),
            ("B", "child", 1),
            ("B", "adult", 3),
        ]
        .into_iter()
        .map(|(area, age, count)| CohortStratum {
            stratum_id: format!("{area}-{age}"),
            area_id: area.into(),
            age_group: age.into(),
            count,
        })
        .collect(),
    }
}

fn facilities() -> Vec<Facility> {
    [
        ("school-zero", "school", 0),
        ("school-one", "school", 1),
        ("work-two", "work", 2),
        ("space-three", "shared_space", 3),
    ]
    .into_iter()
    .map(|(id, kind, capacity)| Facility {
        facility_id: id.into(),
        kind: kind.into(),
        area_id: "A".into(),
        capacity,
    })
    .collect()
}

#[test]
fn population_conserves_strata_and_unique_household_occupancy() {
    let (agents, manifest) = build_agent_population(&input(), &facilities(), 2, 42).unwrap();
    assert_eq!(agents.len(), 8);
    assert_eq!(manifest.agent_count, 8);
    let mut counts = BTreeMap::new();
    let mut households = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for agent in &agents {
        *counts
            .entry((agent.area_id.as_str(), agent.age_group.as_str()))
            .or_insert(0) += 1;
        *households.entry(agent.household_id.as_str()).or_insert(0) += 1;
        assert!(ids.insert(agent.agent_id));
    }
    assert_eq!(
        counts,
        BTreeMap::from([
            (("A", "child"), 3),
            (("A", "adult"), 1),
            (("B", "child"), 1),
            (("B", "adult"), 3),
        ])
    );
    assert_eq!(manifest.household_count, 4);
    assert_eq!(households.len(), 4);
    assert!(households.values().all(|count| *count == 2));
    assert!(manifest.public_promotion_hold);
    let (replay, replay_manifest) = build_agent_population(&input(), &facilities(), 2, 42).unwrap();
    assert_eq!(agents, replay);
    assert_eq!(manifest.output_sha256, replay_manifest.output_sha256);
}

#[test]
fn capacity_limits_leave_excess_demand_unassigned() {
    let (agents, _) = build_agent_population(&input(), &facilities(), 2, 42).unwrap();
    assert_eq!(
        agents
            .iter()
            .filter(|a| a.school_id.as_deref() == Some("school-zero"))
            .count(),
        0
    );
    assert_eq!(agents.iter().filter(|a| a.school_id.is_some()).count(), 1);
    assert_eq!(
        agents.iter().filter(|a| a.workplace_id.is_some()).count(),
        2
    );
    assert_eq!(
        agents
            .iter()
            .filter(|a| a.shared_space_id.is_some())
            .count(),
        3
    );
    assert!(agents
        .iter()
        .all(|a| a.school_id.is_none() || a.age_group == "child"));
    assert!(agents
        .iter()
        .all(|a| a.workplace_id.is_none() || a.age_group == "adult"));
}

#[test]
fn diary_and_graph_retain_scenario_population_boundaries() {
    let (agents, manifest) = build_agent_population(&input(), &facilities(), 2, 42).unwrap();
    let (slots, diary) =
        build_activity_diary(&agents, &manifest.output_sha256, 42, 60, 3.0).unwrap();
    assert_eq!(slots.len(), 24);
    assert_eq!(diary.upstream_population_sha256, manifest.output_sha256);
    let suppressed = BTreeSet::from(["B".into()]);
    let projection = project_graph(
        &agents,
        &manifest.output_sha256,
        manifest.public_promotion_hold,
        true,
        &suppressed,
    )
    .unwrap();
    assert!(!projection.graphrag_index_eligible);
    assert!(projection.public_promotion_hold);
    assert!(projection.nodes.iter().all(|n| n.node_type != "agent"));
    assert!(projection.nodes.iter().all(|n| n.node_id != "area:B"));
}
