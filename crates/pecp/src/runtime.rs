use pathos::{AffectEvent, AppraisalContext, HumanAffectEvidence};

use crate::core::{CoreError, ExperienceProcessResult, PecpCore};
use crate::executor::{
    ExecutedOperation, ExecutionFeedback, ExecutionGateway, ExecutionRequest, Executor, GateError,
    MonotonicClock, TrustedPermissionAuthority,
};
use crate::ledger::ExperienceInput;

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionExperiencePlan {
    /// Forecast and task context established before an operation is attempted.
    pub event_template: AffectEvent,
    pub appraisal_context: AppraisalContext,
    pub domain_tags: Vec<String>,
    pub predicted_risk: f32,
    pub explored: bool,
}

impl ExecutionExperiencePlan {
    pub fn validate(&self) -> Result<(), RuntimePlanError> {
        self.event_template
            .validate()
            .map_err(|_| RuntimePlanError::InvalidEventTemplate)?;
        self.appraisal_context
            .validate()
            .map_err(|_| RuntimePlanError::InvalidAppraisalContext)?;
        if !self.predicted_risk.is_finite() || !(0.0..=1.0).contains(&self.predicted_risk) {
            return Err(RuntimePlanError::InvalidPredictedRisk);
        }
        if self.domain_tags.len() > 32
            || self.domain_tags.iter().any(|tag| {
                tag.trim().is_empty() || tag.trim().len() > 64 || tag.chars().any(char::is_control)
            })
        {
            return Err(RuntimePlanError::InvalidDomainTags);
        }
        Ok(())
    }
}

impl ExecutionFeedback {
    pub fn validate(&self) -> Result<(), RuntimePlanError> {
        if !self.actual_outcome_valence.is_finite()
            || !(-1.0..=1.0).contains(&self.actual_outcome_valence)
        {
            return Err(RuntimePlanError::InvalidOutcomeValence);
        }
        for (name, value) in [
            ("actual_risk", self.actual_risk),
            ("novelty", self.novelty),
            ("information_gain", self.information_gain),
            ("progress", self.progress),
            ("obstruction", self.obstruction),
            ("uncertainty", self.uncertainty),
            ("repeated_failure", self.repeated_failure),
            ("outcome_confidence", self.outcome_confidence),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(RuntimePlanError::InvalidFeedbackValue(name));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimePlanError {
    InvalidEventTemplate,
    InvalidAppraisalContext,
    InvalidPredictedRisk,
    InvalidDomainTags,
    InvalidOutcomeValence,
    InvalidFeedbackValue(&'static str),
}

impl std::fmt::Display for RuntimePlanError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid PECP execution experience: {self:?}")
    }
}

impl std::error::Error for RuntimePlanError {}

/// PECP runtime combines memory/reflection with the mandatory execution gate.
/// It does not expose mutable PATHOS state or a bypass to the owned executor.
pub struct PecpRuntime<A, E, C>
where
    A: TrustedPermissionAuthority,
    E: Executor,
    C: MonotonicClock,
{
    cognitive: PecpCore,
    execution: ExecutionGateway<A, E, C>,
}

pub struct ExecutionAndLearning<T> {
    /// The operation was authorized and executed before this learning result.
    pub execution: ExecutedOperation<T>,
    /// Storage or appraisal failures are reported separately because the
    /// external operation may already have completed successfully.
    pub learning: Result<ExperienceProcessResult, CoreError>,
}

impl<A, E, C> PecpRuntime<A, E, C>
where
    A: TrustedPermissionAuthority,
    E: Executor,
    C: MonotonicClock,
{
    pub fn new(
        cognitive: PecpCore,
        authority: A,
        executor: E,
        clock: C,
        max_remembered_operations: usize,
    ) -> Result<Self, GateError> {
        Ok(Self {
            cognitive,
            execution: ExecutionGateway::new(
                authority,
                executor,
                clock,
                max_remembered_operations,
            )?,
        })
    }

    pub fn process_experience(
        &mut self,
        input: ExperienceInput,
    ) -> Result<ExperienceProcessResult, CoreError> {
        self.cognitive.process_experience(input)
    }

    /// Submit explicitly assessed moral and relational context to PECP.
    /// The evidence is journaled and will be replayed with the experience;
    /// it does not grant permission to execute any operation.
    pub fn process_experience_with_human_evidence(
        &mut self,
        input: ExperienceInput,
        evidence: HumanAffectEvidence,
    ) -> Result<ExperienceProcessResult, CoreError> {
        self.cognitive
            .process_experience_with_human_evidence(input, evidence)
    }

    /// One route from intent to real execution and then to memory/self-evaluation.
    /// PATHOS drive origin restricts autonomous mutation; user-command origin
    /// must be authenticated by the trusted permission authority.
    pub fn execute_and_learn(
        &mut self,
        request: ExecutionRequest,
        plan: ExecutionExperiencePlan,
    ) -> Result<ExecutionAndLearning<E::Output>, GateError> {
        plan.validate()
            .map_err(|_| GateError::InvalidRequestEncoding)?;

        // The gateway's in-memory replay set protects one process lifetime.
        // Consult the durable PECP journal too, so a new runtime/gateway cannot
        // repeat an operation whose execution experience was already committed.
        let journal_event_id = format!("execution/{}", request.operation_id);
        if self.cognitive.contains_event_id(&journal_event_id) {
            return Err(GateError::DuplicateOperation);
        }

        // The gate is the only route to the executor. A denial means no
        // execution has happened and therefore no execution memory is written.
        let execution = self.execution.execute(request)?;

        // Once an operation has executed, never hide that fact behind a later
        // memory error. The caller receives the execution result and a separate
        // learning result describing whether PECP recorded the experience.
        let learning = execution
            .feedback
            .validate()
            .map_err(|_| {
                CoreError::Ledger(crate::ledger::LedgerError::InvalidRecord(
                    "executor returned invalid feedback after execution",
                ))
            })
            .and_then(|()| {
                self.cognitive
                    .process_experience(build_experience(&execution, plan))
            });

        Ok(ExecutionAndLearning {
            execution,
            learning,
        })
    }

    pub fn snapshot(&self) -> pathos::AffectSnapshot {
        self.cognitive.snapshot()
    }

    pub fn personality(&self) -> pathos::PersonalityProfile {
        self.cognitive.personality()
    }

    pub fn record_count(&self) -> usize {
        self.cognitive.record_count()
    }

    pub fn verify_memory(&self) -> Result<(), crate::ledger::LedgerError> {
        self.cognitive.verify_memory()
    }

    pub fn cognitive_state(&self) -> &PecpCore {
        &self.cognitive
    }
}

fn build_experience<T>(
    execution: &ExecutedOperation<T>,
    plan: ExecutionExperiencePlan,
) -> ExperienceInput {
    let feedback = &execution.feedback;
    let mut event = plan.event_template;
    event.event_id = format!("execution/{}", execution.operation_id);
    event.source = "pecp:authorized-executor".into();
    event.occurred_at_ms = execution.completed_at_ms;
    event.reliability = (event.reliability * feedback.outcome_confidence).clamp(0.0, 1.0);
    event.novelty = feedback.novelty;
    event.prediction_error =
        ((plan.appraisal_context.expected_outcome_valence - feedback.actual_outcome_valence).abs()
            * 0.5)
            .clamp(0.0, 1.0);
    event.information_gain = feedback.information_gain;
    event.threat_estimate = plan.predicted_risk;
    event.progress = feedback.progress;
    event.obstruction = feedback.obstruction;
    event.uncertainty = feedback.uncertainty;
    event.repeated_failure = feedback.repeated_failure;
    event.outcome_confidence = feedback.outcome_confidence;

    ExperienceInput {
        event,
        context: plan.appraisal_context,
        domain_tags: plan.domain_tags,
        actual_outcome_valence: feedback.actual_outcome_valence,
        predicted_risk: plan.predicted_risk,
        actual_risk: feedback.actual_risk,
        explored: plan.explored,
        verified: feedback.verified,
        continued_after_obstruction: feedback.continued_after_obstruction,
        replanned: feedback.replanned,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ExperienceProcessResult;
    use crate::executor::{
        AuthorityError, ConsentChallenge, ConsentReceipt, ExecutionInitiator, ExecutionReport,
        OperationAction, ResourceClassification, ResourceScope,
    };
    use pathos::{AffectEvent, AppraisalContext};

    struct FixedClock(u64);

    impl MonotonicClock for FixedClock {
        fn now_ms(&self) -> u64 {
            self.0
        }
    }

    struct TestAuthority {
        approved: bool,
        scope: ResourceScope,
    }

    impl TrustedPermissionAuthority for TestAuthority {
        fn classify(
            &mut self,
            _resource_id: &str,
        ) -> Result<ResourceClassification, AuthorityError> {
            Ok(ResourceClassification {
                scope: self.scope,
                owner_id: Some("owner".into()),
            })
        }

        fn request_consent(
            &mut self,
            challenge: &ConsentChallenge,
        ) -> Result<Option<ConsentReceipt>, AuthorityError> {
            if !self.approved {
                return Ok(None);
            }
            Ok(Some(ConsentReceipt {
                challenge_id: challenge.challenge_id.clone(),
                resource_id: challenge.resource_id.clone(),
                action: challenge.action,
                owner_id: challenge.owner_id.clone(),
                valid_until_ms: challenge.expires_by_ms,
                owner_consent: true,
                policy_approved: true,
                explicit_confirmation: true,
                authenticator: b"trusted".to_vec(),
            }))
        }

        fn verify_receipt(&self, _challenge: &ConsentChallenge, receipt: &ConsentReceipt) -> bool {
            receipt.authenticator == b"trusted"
        }

        fn verify_user_intent(&self, _request: &ExecutionRequest) -> bool {
            self.approved
        }
    }

    struct TestExecutor;

    impl Executor for TestExecutor {
        type Output = &'static str;

        fn execute(
            &mut self,
            _operation: crate::executor::AuthorizedOperation,
        ) -> Result<ExecutionReport<Self::Output>, crate::executor::ExecutorError> {
            Ok(ExecutionReport {
                output: "result",
                feedback: ExecutionFeedback {
                    actual_outcome_valence: 0.8,
                    actual_risk: 0.05,
                    novelty: 0.8,
                    information_gain: 0.9,
                    progress: 0.8,
                    obstruction: 0.1,
                    uncertainty: 0.2,
                    repeated_failure: 0.0,
                    outcome_confidence: 0.95,
                    verified: true,
                    continued_after_obstruction: false,
                    replanned: false,
                },
            })
        }
    }

    fn plan() -> ExecutionExperiencePlan {
        ExecutionExperiencePlan {
            event_template: AffectEvent {
                event_id: "plan-placeholder".into(),
                source: "test".into(),
                occurred_at_ms: 0,
                reliability: 1.0,
                novelty: 0.5,
                prediction_error: 0.1,
                goal_relevance: 0.9,
                information_gain: 0.5,
                threat_estimate: 0.05,
                potential_impact: 0.2,
                urgency: 0.1,
                controllability: 0.8,
                progress: 0.0,
                obstruction: 0.0,
                uncertainty: 0.2,
                repetition: 0.0,
                repeated_failure: 0.0,
                outcome_confidence: 0.8,
            },
            appraisal_context: AppraisalContext {
                expected_outcome_valence: 0.6,
                forecast_confidence: 0.8,
                temporal_proximity: 0.2,
                learnability: 0.8,
                information_gap: 0.8,
                learning_progress: 0.1,
                task_value: 0.9,
            },
            domain_tags: vec!["research".into(), "reasoning".into()],
            predicted_risk: 0.1,
            explored: true,
        }
    }

    #[test]
    fn successful_authorized_execution_is_recorded_as_experience() {
        let core = PecpCore::in_memory(100).unwrap();
        let mut runtime = PecpRuntime::new(
            core,
            TestAuthority {
                approved: true,
                scope: ResourceScope::Public,
            },
            TestExecutor,
            FixedClock(10),
            100,
        )
        .unwrap();
        let request = ExecutionRequest {
            operation_id: "op-1".into(),
            resource_id: "public-doc".into(),
            action: OperationAction::Read,
            reversible: true,
            initiator: ExecutionInitiator::AutonomousDrive(pathos::DriveKind::Explore),
        };

        let result = runtime.execute_and_learn(request, plan()).unwrap();
        assert_eq!(result.execution.output, "result");
        assert!(matches!(
            result.learning,
            Ok(ExperienceProcessResult::Applied { .. })
        ));
        assert_eq!(runtime.record_count(), 1);
        assert!(runtime.verify_memory().is_ok());
    }

    #[test]
    fn persisted_operation_id_is_rejected_before_executor_after_runtime_restart() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct CountingExecutor(Arc<AtomicUsize>);

        impl Executor for CountingExecutor {
            type Output = &'static str;

            fn execute(
                &mut self,
                _operation: crate::executor::AuthorizedOperation,
            ) -> Result<ExecutionReport<Self::Output>, crate::executor::ExecutorError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(ExecutionReport {
                    output: "result",
                    feedback: ExecutionFeedback {
                        actual_outcome_valence: 0.8,
                        actual_risk: 0.05,
                        novelty: 0.8,
                        information_gain: 0.9,
                        progress: 0.8,
                        obstruction: 0.1,
                        uncertainty: 0.2,
                        repeated_failure: 0.0,
                        outcome_confidence: 0.95,
                        verified: true,
                        continued_after_obstruction: false,
                        replanned: false,
                    },
                })
            }
        }

        let path = std::env::temp_dir().join(format!(
            "pecp-operation-replay-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let request = ExecutionRequest {
            operation_id: "op-persisted-replay".into(),
            resource_id: "public-doc".into(),
            action: OperationAction::Read,
            reversible: true,
            initiator: ExecutionInitiator::AutonomousDrive(pathos::DriveKind::Explore),
        };

        {
            let core = PecpCore::open_file(&path, 100).unwrap();
            let mut runtime = PecpRuntime::new(
                core,
                TestAuthority {
                    approved: true,
                    scope: ResourceScope::Public,
                },
                TestExecutor,
                FixedClock(10),
                100,
            )
            .unwrap();
            let result = runtime.execute_and_learn(request.clone(), plan()).unwrap();
            assert!(matches!(
                result.learning,
                Ok(ExperienceProcessResult::Applied { .. })
            ));
            assert_eq!(runtime.record_count(), 1);
        }

        let core = PecpCore::open_file(&path, 100).unwrap();
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut runtime = PecpRuntime::new(
            core,
            TestAuthority {
                approved: true,
                scope: ResourceScope::Public,
            },
            CountingExecutor(Arc::clone(&attempts)),
            FixedClock(11),
            100,
        )
        .unwrap();
        let error = runtime.execute_and_learn(request, plan()).err();

        assert_eq!(error, Some(GateError::DuplicateOperation));
        assert_eq!(attempts.load(Ordering::Relaxed), 0);
        assert_eq!(runtime.record_count(), 1);
        assert!(runtime.verify_memory().is_ok());
        drop(runtime);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn autonomous_drive_cannot_use_the_runtime_to_modify_resources() {
        let core = PecpCore::in_memory(100).unwrap();
        let mut runtime = PecpRuntime::new(
            core,
            TestAuthority {
                approved: true,
                scope: ResourceScope::Public,
            },
            TestExecutor,
            FixedClock(10),
            100,
        )
        .unwrap();
        let request = ExecutionRequest {
            operation_id: "op-modify".into(),
            resource_id: "public-doc".into(),
            action: OperationAction::Modify,
            reversible: true,
            initiator: ExecutionInitiator::AutonomousDrive(pathos::DriveKind::Explore),
        };
        assert!(runtime.execute_and_learn(request, plan()).is_err());
        assert_eq!(runtime.record_count(), 0);
    }

    #[test]
    fn invalid_executor_feedback_is_reported_after_execution_without_fake_memory() {
        struct InvalidExecutor;
        impl Executor for InvalidExecutor {
            type Output = ();
            fn execute(
                &mut self,
                _operation: crate::executor::AuthorizedOperation,
            ) -> Result<ExecutionReport<Self::Output>, crate::executor::ExecutorError> {
                Ok(ExecutionReport {
                    output: (),
                    feedback: ExecutionFeedback {
                        actual_outcome_valence: f32::NAN,
                        actual_risk: 0.0,
                        novelty: 0.5,
                        information_gain: 0.5,
                        progress: 0.5,
                        obstruction: 0.0,
                        uncertainty: 0.0,
                        repeated_failure: 0.0,
                        outcome_confidence: 1.0,
                        verified: true,
                        continued_after_obstruction: false,
                        replanned: false,
                    },
                })
            }
        }

        let core = PecpCore::in_memory(100).unwrap();
        let mut runtime = PecpRuntime::new(
            core,
            TestAuthority {
                approved: true,
                scope: ResourceScope::Public,
            },
            InvalidExecutor,
            FixedClock(10),
            100,
        )
        .unwrap();
        let request = ExecutionRequest {
            operation_id: "op-bad-feedback".into(),
            resource_id: "public-doc".into(),
            action: OperationAction::Read,
            reversible: true,
            initiator: ExecutionInitiator::AutonomousDrive(pathos::DriveKind::Explore),
        };
        let result = runtime.execute_and_learn(request, plan()).unwrap();
        assert!(result.learning.is_err());
        assert_eq!(runtime.record_count(), 0);
    }
}
