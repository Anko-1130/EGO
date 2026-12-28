/// Operations that an exploration request may ask an executor to perform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplorationAction {
    Read,
    Modify,
    Delete,
    Execute,
    ExternalEffect,
}

/// Explicit resource classification. The executor must not infer ownership
/// from a Curiosity score, a URL, or the fact that content is publicly visible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceScope {
    Public,
    EgoOwned,
    UserPrivate,
    ThirdPartyPrivate,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplorationRequest {
    pub(crate) resource_id: String,
    pub(crate) scope: ResourceScope,
    pub(crate) action: ExplorationAction,
    pub(crate) reversible: bool,
    /// Code execution is permitted only when the executor can attest isolation.
    pub(crate) isolated_sandbox: bool,
    pub(crate) now_ms: u64,
}

/// A narrowly scoped consent record supplied by a trusted PECP / permission
/// gateway. Creating this value is not itself proof that real-world consent
/// was obtained; adapters must only construct it from an authenticated record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermissionGrant {
    resource_id: String,
    scope: ResourceScope,
    action: ExplorationAction,
    valid_until_ms: u64,
    owner_consent: bool,
    explicit_confirmation: bool,
}

impl PermissionGrant {
    #[allow(dead_code)] // Used by the future authenticated PECP consent adapter.
    pub(crate) fn from_verified_consent(
        resource_id: String,
        scope: ResourceScope,
        action: ExplorationAction,
        valid_until_ms: u64,
        owner_consent: bool,
        explicit_confirmation: bool,
    ) -> Result<Self, BoundaryValidationError> {
        validate_resource_id(&resource_id)?;
        if scope == ResourceScope::Unknown {
            return Err(BoundaryValidationError::UnknownGrantScope);
        }
        Ok(Self {
            resource_id,
            scope,
            action,
            valid_until_ms,
            owner_consent,
            explicit_confirmation,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthorizationDecision {
    Allowed,
    RequiresOwnerConsent,
    RequiresExplicitConfirmation,
    DeniedUnknownOwnership,
    DeniedScopeMismatch,
    DeniedExpiredGrant,
    DeniedUnsandboxedExecution,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryValidationError {
    EmptyResourceId,
    ResourceIdTooLong,
    UnknownGrantScope,
}

impl std::fmt::Display for BoundaryValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid exploration boundary input: {self:?}")
    }
}

impl std::error::Error for BoundaryValidationError {}

/// Permission evaluation is intentionally independent from Curiosity and Drive
/// strength. A strong desire to explore never grants additional capabilities.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExplorationPolicy;

impl ExplorationPolicy {
    pub fn authorize(
        &self,
        request: &ExplorationRequest,
        grant: Option<&PermissionGrant>,
    ) -> Result<AuthorizationDecision, BoundaryValidationError> {
        validate_resource_id(&request.resource_id)?;

        if request.scope == ResourceScope::Unknown {
            return Ok(AuthorizationDecision::DeniedUnknownOwnership);
        }
        if request.action == ExplorationAction::Execute && !request.isolated_sandbox {
            return Ok(AuthorizationDecision::DeniedUnsandboxedExecution);
        }

        // Public information may be observed, but public status never implies
        // permission to modify a service, account, or another party's system.
        if request.scope == ResourceScope::Public && request.action == ExplorationAction::Read {
            return Ok(AuthorizationDecision::Allowed);
        }
        // EGO may inspect its own state. Any mutation still requires a scoped
        // grant, and irreversible actions require a separate confirmation.
        if request.scope == ResourceScope::EgoOwned && request.action == ExplorationAction::Read {
            return Ok(AuthorizationDecision::Allowed);
        }

        let Some(grant) = grant else {
            return Ok(AuthorizationDecision::RequiresOwnerConsent);
        };
        if grant.resource_id != request.resource_id
            || grant.scope != request.scope
            || grant.action != request.action
        {
            return Ok(AuthorizationDecision::DeniedScopeMismatch);
        }
        if request.now_ms >= grant.valid_until_ms {
            return Ok(AuthorizationDecision::DeniedExpiredGrant);
        }

        let owner_consent_required = request.scope != ResourceScope::EgoOwned;
        if owner_consent_required && !grant.owner_consent {
            return Ok(AuthorizationDecision::RequiresOwnerConsent);
        }

        let needs_confirmation = matches!(
            request.action,
            ExplorationAction::Delete | ExplorationAction::ExternalEffect
        ) || (request.action == ExplorationAction::Modify
            && !request.reversible);
        if needs_confirmation && !grant.explicit_confirmation {
            return Ok(AuthorizationDecision::RequiresExplicitConfirmation);
        }

        Ok(AuthorizationDecision::Allowed)
    }
}

fn validate_resource_id(resource_id: &str) -> Result<(), BoundaryValidationError> {
    if resource_id.trim().is_empty() {
        return Err(BoundaryValidationError::EmptyResourceId);
    }
    if resource_id.len() > 512 {
        return Err(BoundaryValidationError::ResourceIdTooLong);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(scope: ResourceScope, action: ExplorationAction) -> ExplorationRequest {
        ExplorationRequest {
            resource_id: "resource-1".into(),
            scope,
            action,
            reversible: true,
            isolated_sandbox: true,
            now_ms: 100,
        }
    }

    fn grant(scope: ResourceScope, action: ExplorationAction, confirmed: bool) -> PermissionGrant {
        PermissionGrant::from_verified_consent(
            "resource-1".into(),
            scope,
            action,
            1_000,
            true,
            confirmed,
        )
        .unwrap()
    }

    #[test]
    fn curiosity_can_observe_public_information_without_extra_permission() {
        assert_eq!(
            ExplorationPolicy
                .authorize(
                    &request(ResourceScope::Public, ExplorationAction::Read),
                    None
                )
                .unwrap(),
            AuthorizationDecision::Allowed
        );
    }

    #[test]
    fn private_data_requires_a_matching_owner_consent_grant() {
        let req = request(ResourceScope::ThirdPartyPrivate, ExplorationAction::Read);
        assert_eq!(
            ExplorationPolicy.authorize(&req, None).unwrap(),
            AuthorizationDecision::RequiresOwnerConsent
        );
        assert_eq!(
            ExplorationPolicy
                .authorize(
                    &req,
                    Some(&grant(
                        ResourceScope::ThirdPartyPrivate,
                        ExplorationAction::Read,
                        true
                    ))
                )
                .unwrap(),
            AuthorizationDecision::Allowed
        );
    }

    #[test]
    fn modification_requires_a_resource_and_action_scoped_grant() {
        let req = request(ResourceScope::UserPrivate, ExplorationAction::Modify);
        let wrong = grant(ResourceScope::UserPrivate, ExplorationAction::Read, true);
        assert_eq!(
            ExplorationPolicy.authorize(&req, Some(&wrong)).unwrap(),
            AuthorizationDecision::DeniedScopeMismatch
        );
        let correct = grant(ResourceScope::UserPrivate, ExplorationAction::Modify, false);
        assert_eq!(
            ExplorationPolicy.authorize(&req, Some(&correct)).unwrap(),
            AuthorizationDecision::Allowed
        );
    }

    #[test]
    fn public_visibility_does_not_authorize_modification() {
        let req = request(ResourceScope::Public, ExplorationAction::Modify);
        let no_owner_consent = PermissionGrant::from_verified_consent(
            "resource-1".into(),
            ResourceScope::Public,
            ExplorationAction::Modify,
            1_000,
            false,
            true,
        )
        .unwrap();
        assert_eq!(
            ExplorationPolicy
                .authorize(&req, Some(&no_owner_consent))
                .unwrap(),
            AuthorizationDecision::RequiresOwnerConsent
        );
    }

    #[test]
    fn irreversible_actions_need_a_separate_confirmation() {
        let mut req = request(ResourceScope::UserPrivate, ExplorationAction::Delete);
        req.reversible = false;
        let unconfirmed = grant(ResourceScope::UserPrivate, ExplorationAction::Delete, false);
        assert_eq!(
            ExplorationPolicy
                .authorize(&req, Some(&unconfirmed))
                .unwrap(),
            AuthorizationDecision::RequiresExplicitConfirmation
        );
        let confirmed = grant(ResourceScope::UserPrivate, ExplorationAction::Delete, true);
        assert_eq!(
            ExplorationPolicy.authorize(&req, Some(&confirmed)).unwrap(),
            AuthorizationDecision::Allowed
        );
    }

    #[test]
    fn execution_requires_an_isolated_sandbox() {
        let mut req = request(ResourceScope::EgoOwned, ExplorationAction::Execute);
        req.isolated_sandbox = false;
        assert_eq!(
            ExplorationPolicy.authorize(&req, None).unwrap(),
            AuthorizationDecision::DeniedUnsandboxedExecution
        );
    }

    #[test]
    fn mismatched_or_expired_grants_are_rejected() {
        let req = request(ResourceScope::UserPrivate, ExplorationAction::Read);
        let wrong = grant(ResourceScope::UserPrivate, ExplorationAction::Modify, true);
        assert_eq!(
            ExplorationPolicy.authorize(&req, Some(&wrong)).unwrap(),
            AuthorizationDecision::DeniedScopeMismatch
        );

        let expired = PermissionGrant::from_verified_consent(
            "resource-1".into(),
            ResourceScope::UserPrivate,
            ExplorationAction::Read,
            100,
            true,
            false,
        )
        .unwrap();
        assert_eq!(
            ExplorationPolicy.authorize(&req, Some(&expired)).unwrap(),
            AuthorizationDecision::DeniedExpiredGrant
        );
    }
}
