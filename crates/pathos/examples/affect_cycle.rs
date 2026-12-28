use pathos::{AffectEngine, AffectEvent, IngestResult};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pathos = AffectEngine::default();

    let observation = AffectEvent {
        event_id: "new-domain-observation".into(),
        source: "example-environment".into(),
        occurred_at_ms: 1_000,
        reliability: 0.95,
        novelty: 0.9,
        prediction_error: 0.35,
        goal_relevance: 0.85,
        information_gain: 0.9,
        threat_estimate: 0.05,
        potential_impact: 0.2,
        urgency: 0.1,
        controllability: 0.7,
        progress: 0.0,
        obstruction: 0.0,
        uncertainty: 0.4,
        repetition: 0.0,
        repeated_failure: 0.0,
        outcome_confidence: 0.0,
    };

    match pathos.ingest(observation)? {
        IngestResult::Applied(snapshot) => {
            println!("Affect state: {:#?}", snapshot.state);
            println!("Generated drives:");
            for drive in snapshot.drives {
                println!(
                    "- {:?}: intensity={:.3}, priority={:.3}, confidence={:.3}",
                    drive.kind, drive.intensity, drive.priority, drive.confidence
                );
                println!("  reasons: {:?}", drive.reason_codes);
                println!("  source events: {:?}", drive.origin_event_ids);
            }

            let decision = pathos.arbitrate_drives(1_000);
            println!("Arbitrated intent: {:?}", decision.primary);
            for selection in decision.selected {
                println!(
                    "- {:?} ({:?}), score={:.3}",
                    selection.kind, selection.role, selection.score
                );
            }
        }
        IngestResult::Duplicate { event_id } => {
            println!("Ignored duplicate event: {event_id}");
        }
    }

    Ok(())
}
