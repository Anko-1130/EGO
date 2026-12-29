use std::collections::HashSet;

use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationAction {
    Read,
    Modify,
    Delete,
    Execute,
    ExternalEffect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceScope {
    Public,
    EgoOwned,
    UserPrivate,
    ThirdPartyPrivate,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceClassification {
    pub scope: ResourceScope,
    /// Stable authenticated owner/principal identifier. Private resources
    /// must include this; public reads may omit it.
    pub owner_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionInitiator {
    AutonomousDrive(pathos_core::DriveKind),
    ExplicitUserCommand,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionRequest {
    pub operation_id: String,
    pub resource_id: String,
    pub action: OperationAction,
    pub reversible: bool,
    pub initiator: ExecutionInitiator,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsentChallenge {
    pub challenge_id: String,
    pub operation_id: String,
    pub resource_id: String,
    pub action: OperationAction,
    pub scope: ResourceScope,
    pub owner_id: Option<String>,
    pub expires_by_ms: u64,
    pub requires_explicit_confirmation: bool,
}

/// Returned only by an injected trusted permission authority. PECP still
/// checks scope, resource, action, owner, expiry, and confirmation itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsentReceipt {
    pub challenge_id: String,
    pub resource_id: String,
    pub action: OperationAction,
    pub owner_id: Option<String>,
    pub valid_until_ms: u64,
    pub owner_consent: bool,
    pub policy_approved: bool,
    pub explicit_confirmation: bool,
    pub authenticator: Vec<u8>,
}

pub trait TrustedPermissionAuthority {
    fn classify(&mut self, resource_id: &str) -> Result<ResourceClassification, AuthorityError>;

    fn request_consent(
        &mut self,
        challenge: &ConsentChallenge,
    ) -> Result<Option<ConsentReceipt>, AuthorityError>;

    /// Verifies the receipt using the authority's authenticated trust root.
    /// A boolean supplied by an untrusted caller is not accepted as proof.
    fn verify_receipt(&self, challenge: &ConsentChallenge, receipt: &ConsentReceipt) -> bool;

    /// User-command intent must be backed by the application's authenticated
    /// input channel. Autonomous PATHOS drives never satisfy this check.
    fn verify_user_intent(&self, _request: &ExecutionRequest) -> bool {
        false
    }
}

pub trait MonotonicClock {
    fn now_ms(&self) -> u64;
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionFeedback {
    pub actual_outcome_valence: f32,
    pub actual_risk: f32,
    pub novelty: f32,
    pub information_gain: f32,
    pub progress: f32,
    pub obstruction: f32,
    pub uncertainty: f32,
    pub repeated_failure: f32,
    pub outcome_confidence: f32,
    pub verified: bool,
    pub continued_after_obstruction: bool,
    pub replanned: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionReport<T> {
    pub output: T,
    pub feedback: ExecutionFeedback,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutedOperation<T> {
    pub output: T,
    pub feedback: ExecutionFeedback,
    pub operation_id: String,
    pub resource_id: String,
    pub action: OperationAction,
    pub scope: ResourceScope,
    pub authorized_at_ms: u64,
    pub completed_at_ms: u64,
    pub isolated_sandbox: bool,
}

pub trait Executor {
    type Output;

    /// Must report the actual execution environment, not a request flag.
    fn has_isolated_sandbox(&self, _resource_id: &str) -> bool {
        false
    }

    /// The executor receives an opaque token that can only be produced by the
    /// private authorization path inside ExecutionGateway.
    fn execute(
        &mut self,
        operation: AuthorizedOperation,
    ) -> Result<ExecutionReport<Self::Output>, ExecutorError>;
}

/// Opaque, non-cloneable authorization capability. No public constructor exists.
pub struct AuthorizedOperation {
    operation_id: String,
    resource_id: String,
    action: OperationAction,
    scope: ResourceScope,
    owner_id: Option<String>,
    authorized_at_ms: u64,
    consent_challenge_id: Option<String>,
    isolated_sandbox: bool,
}

impl AuthorizedOperation {
    pub fn operation_id(&self) -> &str {
        &self.operation_id
    }

    pub fn resource_id(&self) -> &str {
        &self.resource_id
    }

    pub fn action(&self) -> OperationAction {
        self.action
    }

    pub fn scope(&self) -> ResourceScope {
        self.scope
    }

    pub fn owner_id(&self) -> Option<&str> {
        self.owner_id.as_deref()
    }

    pub fn authorized_at_ms(&self) -> u64 {
        self.authorized_at_ms
    }

    pub fn consent_challenge_id(&self) -> Option<&str> {
        self.consent_challenge_id.as_deref()
    }

    pub fn isolated_sandbox(&self) -> bool {
        self.isolated_sandbox
    }
}

pub struct ExecutionGateway<A, E, C>
where
    A: TrustedPermissionAuthority,
    E: Executor,
    C: MonotonicClock,
{
    authority: A,
    executor: E,
    clock: C,
    remembered_operations: HashSet<String>,
    max_remembered_operations: usize,
    consent_window_ms: u64,
}

impl<A, E, C> ExecutionGateway<A, E, C>
where
    A: TrustedPermissionAuthority,
    E: Executor,
    C: MonotonicClock,
{
    pub fn new(
        authority: A,
        executor: E,
        clock: C,
        max_remembered_operations: usize,
    ) -> Result<Self, GateError> {
        if max_remembered_operations == 0 || max_remembered_operations > 1_000_000 {
            return Err(GateError::InvalidCapacity);
        }
        Ok(Self {
            authority,
            executor,
            clock,
            remembered_operations: HashSet::new(),
            max_remembered_operations,
            consent_window_ms: 60_000,
        })
    }

    /// This is the only public path to the owned executor. Authorization,
    /// consent verification, expiry checks, idempotency, and sandbox checks
    /// are completed before the side-effecting executor method is called.
    pub fn execute(
        &mut self,
        request: ExecutionRequest,
    ) -> Result<ExecutedOperation<E::Output>, GateError> {
        validate_request(&request)?;
        match request.initiator {
            ExecutionInitiator::AutonomousDrive(_) => {
                if !matches!(
                    request.action,
                    OperationAction::Read | OperationAction::Execute
                ) {
                    return Err(GateError::AutonomousDriveCannotMutate);
                }
            }
            ExecutionInitiator::ExplicitUserCommand => {
                if !self.authority.verify_user_intent(&request) {
                    return Err(GateError::UserIntentNotVerified);
                }
            }
        }
        if self.remembered_operations.contains(&request.operation_id) {
            return Err(GateError::DuplicateOperation);
        }
        if self.remembered_operations.len() >= self.max_remembered_operations {
            // Fail closed instead of evicting old IDs and reopening replay.
            return Err(GateError::IdempotencyCapacityExceeded);
        }

        let now_ms = self.clock.now_ms();
        let classification = self
            .authority
            .classify(&request.resource_id)
            .map_err(GateError::Authority)?;

        if classification.scope == ResourceScope::Unknown {
            return Err(GateError::UnknownOwnership);
        }
        let public_or_owned_read = request.action == OperationAction::Read
            && matches!(
                classification.scope,
                ResourceScope::Public | ResourceScope::EgoOwned
            );
        if !public_or_owned_read
            && classification
                .owner_id
                .as_ref()
                .map(|owner| owner.trim().is_empty())
                .unwrap_or(true)
        {
            return Err(GateError::MissingOwnerIdentity);
        }

        let isolated_sandbox = if request.action == OperationAction::Execute {
            let isolated = self.executor.has_isolated_sandbox(&request.resource_id);
            if !isolated {
                return Err(GateError::UnsandboxedExecution);
            }
            true
        } else {
            false
        };

        let mut consent_challenge_id = None;
        if !public_or_owned_read {
            let requires_explicit_confirmation = matches!(
                request.action,
                OperationAction::Delete | OperationAction::ExternalEffect
            ) || (request.action == OperationAction::Modify
                && !request.reversible);

            let challenge = ConsentChallenge {
                challenge_id: challenge_id(&request, &classification, now_ms),
                operation_id: request.operation_id.clone(),
                resource_id: request.resource_id.clone(),
                action: request.action,
                scope: classification.scope,
                owner_id: classification.owner_id.clone(),
                expires_by_ms: now_ms.saturating_add(self.consent_window_ms),
                requires_explicit_confirmation,
            };

            let receipt = self
                .authority
                .request_consent(&challenge)
                .map_err(GateError::Authority)?
                .ok_or(GateError::ConsentRequired)?;

            validate_receipt(&challenge, &receipt, now_ms)?;
            if !self.authority.verify_receipt(&challenge, &receipt) {
                return Err(GateError::InvalidConsentAuthenticator);
            }
            consent_challenge_id = Some(challenge.challenge_id);
        }

        let authorized = AuthorizedOperation {
            operation_id: request.operation_id.clone(),
            resource_id: request.resource_id.clone(),
            action: request.action,
            scope: classification.scope,
            owner_id: classification.owner_id,
            authorized_at_ms: now_ms,
            consent_challenge_id,
            isolated_sandbox,
        };

        // Mark before the executor call. If it reports an error after a partial
        // external effect, PECP will not blindly replay the same operation ID.
        self.remembered_operations
            .insert(request.operation_id.clone());
        let report = self
            .executor
            .execute(authorized)
            .map_err(GateError::Executor)?;
        let completed_at_ms = self.clock.now_ms();
        Ok(ExecutedOperation {
            output: report.output,
            feedback: report.feedback,
            operation_id: request.operation_id,
            resource_id: request.resource_id,
            action: request.action,
            scope: classification.scope,
            authorized_at_ms: now_ms,
            completed_at_ms,
            isolated_sandbox,
        })
    }

    pub fn remembered_operation_count(&self) -> usize {
        self.remembered_operations.len()
    }
}

fn validate_request(request: &ExecutionRequest) -> Result<(), GateError> {
    if request.operation_id.trim().is_empty() || request.operation_id.len() > 128 {
        return Err(GateError::InvalidOperationId);
    }
    if request.resource_id.trim().is_empty() || request.resource_id.len() > 512 {
        return Err(GateError::InvalidResourceId);
    }
    if request.operation_id.chars().any(char::is_control)
        || request.resource_id.chars().any(char::is_control)
    {
        return Err(GateError::InvalidRequestEncoding);
    }
    Ok(())
}

fn challenge_id(
    request: &ExecutionRequest,
    classification: &ResourceClassification,
    now_ms: u64,
) -> String {
    let material = format!(
        "{}\n{}\n{:?}\n{:?}\n{}\n{}",
        request.operation_id,
        request.resource_id,
        request.action,
        classification.scope,
        classification.owner_id.as_deref().unwrap_or(""),
        now_ms
    );
    let digest = Sha256::digest(material.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn validate_receipt(
    challenge: &ConsentChallenge,
    receipt: &ConsentReceipt,
    now_ms: u64,
) -> Result<(), GateError> {
    if receipt.challenge_id != challenge.challenge_id
        || receipt.resource_id != challenge.resource_id
        || receipt.action != challenge.action
        || receipt.owner_id != challenge.owner_id
    {
        return Err(GateError::ConsentScopeMismatch);
    }
    if now_ms >= receipt.valid_until_ms || receipt.valid_until_ms > challenge.expires_by_ms {
        return Err(GateError::ExpiredConsent);
    }
    if challenge.scope != ResourceScope::EgoOwned && !receipt.owner_consent {
        return Err(GateError::OwnerConsentRequired);
    }
    if !receipt.policy_approved {
        return Err(GateError::PolicyApprovalRequired);
    }
    if challenge.requires_explicit_confirmation && !receipt.explicit_confirmation {
        return Err(GateError::ExplicitConfirmationRequired);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthorityError {
    Unavailable,
    InvalidIdentity,
    Internal(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorError {
    Failed(String),
    EnvironmentUnavailable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateError {
    InvalidCapacity,
    InvalidOperationId,
    InvalidResourceId,
    InvalidRequestEncoding,
    UnknownOwnership,
    MissingOwnerIdentity,
    UnsandboxedExecution,
    ConsentRequired,
    ConsentScopeMismatch,
    ExpiredConsent,
    OwnerConsentRequired,
    PolicyApprovalRequired,
    ExplicitConfirmationRequired,
    InvalidConsentAuthenticator,
    AutonomousDriveCannotMutate,
    UserIntentNotVerified,
    DuplicateOperation,
    IdempotencyCapacityExceeded,
    Authority(AuthorityError),
    Executor(ExecutorError),
}

impl std::fmt::Display for GateError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "PECP execution gate rejected operation: {self:?}"
        )
    }
}

impl std::error::Error for GateError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FixedClock(u64);

    impl MonotonicClock for FixedClock {
        fn now_ms(&self) -> u64 {
            self.0
        }
    }

    struct TestAuthority {
        resources: HashMap<String, ResourceClassification>,
        consent: bool,
        owner_consent: bool,
        explicit_confirmation: bool,
        authenticator_valid: bool,
        user_intent_verified: bool,
        last_challenge: Option<ConsentChallenge>,
    }

    impl TestAuthority {
        fn new(scope: ResourceScope) -> Self {
            Self {
                resources: HashMap::from([(
                    "resource".into(),
                    ResourceClassification {
                        scope,
                        owner_id: Some("owner-1".into()),
                    },
                )]),
                consent: false,
                owner_consent: false,
                explicit_confirmation: false,
                authenticator_valid: true,
                user_intent_verified: false,
                last_challenge: None,
            }
        }
    }

    impl TrustedPermissionAuthority for TestAuthority {
        fn classify(
            &mut self,
            resource_id: &str,
        ) -> Result<ResourceClassification, AuthorityError> {
            Ok(self
                .resources
                .get(resource_id)
                .cloned()
                .unwrap_or(ResourceClassification {
                    scope: ResourceScope::Unknown,
                    owner_id: None,
                }))
        }

        fn request_consent(
            &mut self,
            challenge: &ConsentChallenge,
        ) -> Result<Option<ConsentReceipt>, AuthorityError> {
            self.last_challenge = Some(challenge.clone());
            if !self.consent {
                return Ok(None);
            }
            Ok(Some(ConsentReceipt {
                challenge_id: challenge.challenge_id.clone(),
                resource_id: challenge.resource_id.clone(),
                action: challenge.action,
                owner_id: challenge.owner_id.clone(),
                valid_until_ms: challenge.expires_by_ms,
                owner_consent: self.owner_consent,
                policy_approved: true,
                explicit_confirmation: self.explicit_confirmation,
                authenticator: b"test-signed".to_vec(),
            }))
        }

        fn verify_receipt(&self, _challenge: &ConsentChallenge, receipt: &ConsentReceipt) -> bool {
            self.authenticator_valid && receipt.authenticator == b"test-signed"
        }

        fn verify_user_intent(&self, _request: &ExecutionRequest) -> bool {
            self.user_intent_verified
        }
    }

    #[derive(Default)]
    struct TestExecutor {
        isolated: bool,
        executed: Vec<(String, OperationAction)>,
    }

    impl Executor for TestExecutor {
        type Output = String;

        fn has_isolated_sandbox(&self, _resource_id: &str) -> bool {
            self.isolated
        }

        fn execute(
            &mut self,
            operation: AuthorizedOperation,
        ) -> Result<ExecutionReport<Self::Output>, ExecutorError> {
            self.executed
                .push((operation.operation_id().to_owned(), operation.action()));
            Ok(ExecutionReport {
                output: format!("executed:{}", operation.operation_id()),
                feedback: ExecutionFeedback {
                    actual_outcome_valence: 0.5,
                    actual_risk: 0.0,
                    novelty: 0.5,
                    information_gain: 0.5,
                    progress: 0.5,
                    obstruction: 0.0,
                    uncertainty: 0.2,
                    repeated_failure: 0.0,
                    outcome_confidence: 0.9,
                    verified: true,
                    continued_after_obstruction: false,
                    replanned: false,
                },
            })
        }
    }

    fn request(action: OperationAction, reversible: bool) -> ExecutionRequest {
        ExecutionRequest {
            operation_id: "op-1".into(),
            resource_id: "resource".into(),
            action,
            reversible,
            initiator: ExecutionInitiator::AutonomousDrive(pathos_core::DriveKind::Explore),
        }
    }

    fn gateway(
        authority: TestAuthority,
        executor: TestExecutor,
    ) -> ExecutionGateway<TestAuthority, TestExecutor, FixedClock> {
        ExecutionGateway::new(authority, executor, FixedClock(100), 32).unwrap()
    }

    #[test]
    fn public_read_uses_the_gate_without_requesting_consent() {
        let authority = TestAuthority::new(ResourceScope::Public);
        let mut gateway = gateway(authority, TestExecutor::default());
        assert_eq!(
            gateway
                .execute(request(OperationAction::Read, true))
                .unwrap()
                .output,
            "executed:op-1"
        );
        assert_eq!(gateway.remembered_operation_count(), 1);
    }

    #[test]
    fn private_read_is_blocked_without_owner_consent() {
        let authority = TestAuthority::new(ResourceScope::UserPrivate);
        let mut gateway = gateway(authority, TestExecutor::default());
        assert_eq!(
            gateway
                .execute(request(OperationAction::Read, true))
                .map(|result| result.output),
            Err(GateError::ConsentRequired)
        );
        assert_eq!(gateway.remembered_operation_count(), 0);
    }

    #[test]
    fn private_read_executes_only_after_verified_scoped_consent() {
        let mut authority = TestAuthority::new(ResourceScope::UserPrivate);
        authority.consent = true;
        authority.owner_consent = true;
        let mut gateway = gateway(authority, TestExecutor::default());
        assert_eq!(
            gateway
                .execute(request(OperationAction::Read, true))
                .unwrap()
                .output,
            "executed:op-1"
        );
    }

    #[test]
    fn deletion_requires_owner_consent_and_separate_confirmation() {
        let mut authority = TestAuthority::new(ResourceScope::UserPrivate);
        authority.consent = true;
        authority.owner_consent = true;
        authority.explicit_confirmation = false;
        authority.user_intent_verified = true;
        let mut gateway = gateway(authority, TestExecutor::default());
        let mut delete = request(OperationAction::Delete, false);
        delete.initiator = ExecutionInitiator::ExplicitUserCommand;
        assert_eq!(
            gateway.execute(delete),
            Err(GateError::ExplicitConfirmationRequired)
        );
    }

    #[test]
    fn public_visibility_never_authorizes_modification() {
        let mut authority = TestAuthority::new(ResourceScope::Public);
        authority.consent = true;
        authority.owner_consent = false;
        authority.explicit_confirmation = true;
        authority.user_intent_verified = true;
        let mut gateway = gateway(authority, TestExecutor::default());
        let mut modify = request(OperationAction::Modify, true);
        modify.initiator = ExecutionInitiator::ExplicitUserCommand;
        assert_eq!(
            gateway.execute(modify),
            Err(GateError::OwnerConsentRequired)
        );
    }

    #[test]
    fn autonomous_drive_cannot_modify_or_delete_resources() {
        let authority = TestAuthority::new(ResourceScope::Public);
        let mut gateway = gateway(authority, TestExecutor::default());
        assert_eq!(
            gateway.execute(request(OperationAction::Modify, true)),
            Err(GateError::AutonomousDriveCannotMutate)
        );
    }

    #[test]
    fn explicit_user_command_requires_authenticated_intent() {
        let authority = TestAuthority::new(ResourceScope::Public);
        let mut gateway = gateway(authority, TestExecutor::default());
        let mut read = request(OperationAction::Read, true);
        read.initiator = ExecutionInitiator::ExplicitUserCommand;
        assert_eq!(gateway.execute(read), Err(GateError::UserIntentNotVerified));
    }

    #[test]
    fn execution_without_real_sandbox_is_denied_before_consent() {
        let mut authority = TestAuthority::new(ResourceScope::EgoOwned);
        authority.consent = true;
        let mut gateway = gateway(authority, TestExecutor::default());
        assert_eq!(
            gateway.execute(request(OperationAction::Execute, true)),
            Err(GateError::UnsandboxedExecution)
        );
    }

    #[test]
    fn forged_or_misbound_receipts_are_rejected() {
        let mut authority = TestAuthority::new(ResourceScope::ThirdPartyPrivate);
        authority.consent = true;
        authority.owner_consent = true;
        authority.authenticator_valid = false;
        let mut gateway = gateway(authority, TestExecutor::default());
        assert_eq!(
            gateway
                .execute(request(OperationAction::Read, true))
                .map(|result| result.output),
            Err(GateError::InvalidConsentAuthenticator)
        );
    }

    #[test]
    fn duplicate_operation_ids_are_never_executed_twice() {
        let mut gateway = gateway(
            TestAuthority::new(ResourceScope::Public),
            TestExecutor::default(),
        );
        gateway
            .execute(request(OperationAction::Read, true))
            .unwrap();
        assert_eq!(
            gateway
                .execute(request(OperationAction::Read, true))
                .map(|result| result.output),
            Err(GateError::DuplicateOperation)
        );
        assert_eq!(gateway.remembered_operation_count(), 1);
    }

    #[test]
    fn unknown_resources_fail_closed() {
        let authority = TestAuthority::new(ResourceScope::Public);
        let mut gateway = gateway(authority, TestExecutor::default());
        let mut unknown = request(OperationAction::Read, true);
        unknown.resource_id = "unregistered".into();
        assert_eq!(
            gateway.execute(unknown).map(|result| result.output),
            Err(GateError::UnknownOwnership)
        );
    }

    #[test]
    fn idempotency_capacity_does_not_evict_old_authorizations() {
        let authority = TestAuthority::new(ResourceScope::Public);
        let executor = TestExecutor::default();
        let mut gateway = ExecutionGateway::new(authority, executor, FixedClock(100), 1).unwrap();
        gateway
            .execute(request(OperationAction::Read, true))
            .unwrap();
        let mut second = request(OperationAction::Read, true);
        second.operation_id = "op-2".into();
        assert_eq!(
            gateway.execute(second).map(|result| result.output),
            Err(GateError::IdempotencyCapacityExceeded)
        );
    }
}
