use std::fmt;

const MAX_OWNER_ID_BYTES: usize = 128;
const MAX_CHALLENGE_ID_BYTES: usize = 128;
const MAX_CHALLENGE_TTL_MS: u64 = 60_000;
const MAX_CONSENT_TTL_MS: u64 = 12 * 60 * 60 * 1_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryAccessAction {
    Recall,
    Learn,
    Feedback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryAccessError {
    InvalidOwner,
    InvalidChallenge,
    InvalidLifetime,
    ChallengeMissing,
    ChallengeExpired,
    ConsentMissing,
    ConsentExpired,
    OwnerMismatch,
    ActionMismatch,
    PermitExpired,
}

impl fmt::Display for MemoryAccessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "PECP memory access denied: {self:?}")
    }
}

impl std::error::Error for MemoryAccessError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryConsentChallenge {
    challenge_id: String,
    owner_id: String,
    expires_by_ms: u64,
}

impl MemoryConsentChallenge {
    pub fn challenge_id(&self) -> &str {
        &self.challenge_id
    }

    pub fn expires_by_ms(&self) -> u64 {
        self.expires_by_ms
    }
}

/// Opaque short-lived capability. Its fields and constructor are private;
/// callers cannot turn an untrusted boolean into a memory permission.
#[derive(Debug)]
pub struct MemoryAccessPermit {
    owner_id: String,
    action: MemoryAccessAction,
    grant_id: String,
    expires_by_ms: u64,
}

impl MemoryAccessPermit {
    pub fn validate(
        &self,
        owner_id: &str,
        action: MemoryAccessAction,
        now_ms: u64,
    ) -> Result<(), MemoryAccessError> {
        if self.owner_id != owner_id {
            return Err(MemoryAccessError::OwnerMismatch);
        }
        if self.action != action {
            return Err(MemoryAccessError::ActionMismatch);
        }
        if now_ms > self.expires_by_ms {
            return Err(MemoryAccessError::PermitExpired);
        }
        if self.grant_id.is_empty() {
            return Err(MemoryAccessError::ConsentMissing);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ActiveGrant {
    grant_id: String,
    owner_id: String,
    expires_by_ms: u64,
}

/// PECP's fail-closed gate for persistent user memory. Consent is scoped to
/// this local runtime process and expires automatically; restart defaults to
/// disabled. The caller must issue a fresh challenge before enabling it.
#[derive(Debug, Default)]
pub struct MemoryAccessController {
    pending_challenge: Option<MemoryConsentChallenge>,
    active_grant: Option<ActiveGrant>,
}

impl MemoryAccessController {
    pub fn issue_challenge(
        &mut self,
        challenge_id: String,
        owner_id: &str,
        now_ms: u64,
        lifetime_ms: u64,
    ) -> Result<MemoryConsentChallenge, MemoryAccessError> {
        validate_owner(owner_id)?;
        if challenge_id.trim().is_empty()
            || challenge_id.len() > MAX_CHALLENGE_ID_BYTES
            || challenge_id.chars().any(char::is_control)
        {
            return Err(MemoryAccessError::InvalidChallenge);
        }
        if lifetime_ms == 0 || lifetime_ms > MAX_CHALLENGE_TTL_MS {
            return Err(MemoryAccessError::InvalidLifetime);
        }
        let challenge = MemoryConsentChallenge {
            challenge_id,
            owner_id: owner_id.to_owned(),
            expires_by_ms: now_ms.saturating_add(lifetime_ms),
        };
        self.pending_challenge = Some(challenge.clone());
        Ok(challenge)
    }

    pub fn grant(
        &mut self,
        challenge_id: &str,
        owner_id: &str,
        now_ms: u64,
        lifetime_ms: u64,
        explicitly_confirmed: bool,
    ) -> Result<u64, MemoryAccessError> {
        validate_owner(owner_id)?;
        if !explicitly_confirmed {
            self.revoke();
            return Err(MemoryAccessError::ConsentMissing);
        }
        if lifetime_ms == 0 || lifetime_ms > MAX_CONSENT_TTL_MS {
            return Err(MemoryAccessError::InvalidLifetime);
        }
        let pending = self
            .pending_challenge
            .as_ref()
            .ok_or(MemoryAccessError::ChallengeMissing)?;
        if pending.challenge_id != challenge_id {
            return Err(MemoryAccessError::InvalidChallenge);
        }
        if pending.owner_id != owner_id {
            return Err(MemoryAccessError::OwnerMismatch);
        }

        // Consume only after the challenge ID and owner binding are verified.
        // An expired matching challenge is still consumed, preserving one-time use.
        let challenge = self
            .pending_challenge
            .take()
            .ok_or(MemoryAccessError::ChallengeMissing)?;
        if now_ms > challenge.expires_by_ms {
            return Err(MemoryAccessError::ChallengeExpired);
        }
        let expires_by_ms = now_ms.saturating_add(lifetime_ms);
        self.active_grant = Some(ActiveGrant {
            grant_id: challenge.challenge_id,
            owner_id: challenge.owner_id,
            expires_by_ms,
        });
        Ok(expires_by_ms)
    }

    pub fn authorize(
        &self,
        owner_id: &str,
        action: MemoryAccessAction,
        now_ms: u64,
    ) -> Result<MemoryAccessPermit, MemoryAccessError> {
        validate_owner(owner_id)?;
        let grant = self
            .active_grant
            .as_ref()
            .ok_or(MemoryAccessError::ConsentMissing)?;
        if grant.owner_id != owner_id {
            return Err(MemoryAccessError::OwnerMismatch);
        }
        if now_ms > grant.expires_by_ms {
            return Err(MemoryAccessError::ConsentExpired);
        }
        Ok(MemoryAccessPermit {
            owner_id: grant.owner_id.clone(),
            action,
            grant_id: grant.grant_id.clone(),
            expires_by_ms: grant.expires_by_ms,
        })
    }

    pub fn revoke(&mut self) {
        self.pending_challenge = None;
        self.active_grant = None;
    }

    pub fn is_enabled(&self, now_ms: u64) -> bool {
        self.active_grant
            .as_ref()
            .map(|grant| now_ms <= grant.expires_by_ms)
            .unwrap_or(false)
    }
}

fn validate_owner(owner_id: &str) -> Result<(), MemoryAccessError> {
    if owner_id.trim().is_empty()
        || owner_id.len() > MAX_OWNER_ID_BYTES
        || owner_id.chars().any(char::is_control)
    {
        return Err(MemoryAccessError::InvalidOwner);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant(controller: &mut MemoryAccessController, now_ms: u64) {
        let challenge = controller
            .issue_challenge("challenge-1".into(), "local-owner", now_ms, 1_000)
            .unwrap();
        controller
            .grant(
                challenge.challenge_id(),
                "local-owner",
                now_ms + 1,
                5_000,
                true,
            )
            .unwrap();
    }

    #[test]
    fn memory_access_is_disabled_by_default_and_after_revoke() {
        let mut controller = MemoryAccessController::default();
        assert!(!controller.is_enabled(0));
        assert!(matches!(
            controller.authorize("local-owner", MemoryAccessAction::Recall, 0),
            Err(MemoryAccessError::ConsentMissing)
        ));
        grant(&mut controller, 10);
        assert!(controller.is_enabled(11));
        controller.revoke();
        assert!(!controller.is_enabled(12));
        assert!(matches!(
            controller.authorize("local-owner", MemoryAccessAction::Learn, 12),
            Err(MemoryAccessError::ConsentMissing)
        ));
    }

    #[test]
    fn challenge_is_one_time_owner_bound_and_expires() {
        let mut controller = MemoryAccessController::default();
        let challenge = controller
            .issue_challenge("challenge-2".into(), "local-owner", 100, 50)
            .unwrap();
        assert_eq!(
            controller.grant(challenge.challenge_id(), "other-owner", 101, 500, true),
            Err(MemoryAccessError::OwnerMismatch)
        );
        assert_eq!(
            controller.grant(challenge.challenge_id(), "local-owner", 151, 500, true),
            Err(MemoryAccessError::ChallengeExpired)
        );
        assert_eq!(
            controller.grant(challenge.challenge_id(), "local-owner", 152, 500, true),
            Err(MemoryAccessError::ChallengeMissing)
        );
    }

    #[test]
    fn permits_are_owner_action_and_expiry_bound() {
        let mut controller = MemoryAccessController::default();
        grant(&mut controller, 100);
        let permit = controller
            .authorize("local-owner", MemoryAccessAction::Learn, 101)
            .unwrap();
        assert!(permit
            .validate("local-owner", MemoryAccessAction::Learn, 102)
            .is_ok());
        assert_eq!(
            permit.validate("other-owner", MemoryAccessAction::Learn, 102),
            Err(MemoryAccessError::OwnerMismatch)
        );
        assert_eq!(
            permit.validate("local-owner", MemoryAccessAction::Recall, 102),
            Err(MemoryAccessError::ActionMismatch)
        );
        assert_eq!(
            permit.validate("local-owner", MemoryAccessAction::Learn, 5_102),
            Err(MemoryAccessError::PermitExpired)
        );
    }

    #[test]
    fn denied_confirmation_and_invalid_lifetime_fail_closed() {
        let mut controller = MemoryAccessController::default();
        let challenge = controller
            .issue_challenge("challenge-3".into(), "local-owner", 0, 1_000)
            .unwrap();
        assert_eq!(
            controller.grant(challenge.challenge_id(), "local-owner", 1, 1_000, false),
            Err(MemoryAccessError::ConsentMissing)
        );
        assert!(matches!(
            controller.issue_challenge("bad".into(), "local-owner", 0, 60_001),
            Err(MemoryAccessError::InvalidLifetime)
        ));
    }
}
