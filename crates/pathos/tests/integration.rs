use pathos::{AffectEngine, AffectEvent, IngestResult};

fn event(id: &str, at: u64) -> AffectEvent {
    AffectEvent {
        event_id: id.into(),
        source: "integration-test".into(),
        occurred_at_ms: at,
        reliability: 1.0,
        novelty: 0.7,
        prediction_error: 0.2,
        goal_relevance: 0.9,
        information_gain: 0.8,
        threat_estimate: 0.0,
        potential_impact: 0.0,
        urgency: 0.0,
        controllability: 0.7,
        progress: 0.0,
        obstruction: 0.0,
        uncertainty: 0.3,
        repetition: 0.0,
        repeated_failure: 0.0,
        outcome_confidence: 0.0,
    }
}

#[test]
fn end_to_end_event_updates_state_and_exposes_reasoned_drives() {
    let mut pathos = AffectEngine::default();

    let result = pathos.ingest(event("first-observation", 1_000)).unwrap();
    let IngestResult::Applied(snapshot) = result else {
        panic!("first event must be applied");
    };

    assert!(snapshot.state.effective_channels().curiosity > 0.0);
    assert!(!snapshot.drives.is_empty());
    assert!(snapshot
        .drives
        .iter()
        .all(|drive| !drive.reason_codes.is_empty()));
    assert!(snapshot
        .drives
        .iter()
        .all(|drive| drive.expires_at_ms >= 1_000));
}

#[test]
fn idle_time_reduces_fast_affect_without_rewriting_baseline() {
    let mut pathos = AffectEngine::default();
    pathos.ingest(event("observation", 1_000)).unwrap();

    let baseline_before = pathos.state().mood_baseline;
    let curiosity_before = pathos.state().phasic.curiosity;
    pathos.advance_to(11_000).unwrap();

    assert!(pathos.state().phasic.curiosity < curiosity_before);
    assert_eq!(pathos.state().mood_baseline, baseline_before);
}
