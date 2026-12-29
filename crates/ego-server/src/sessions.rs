use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::sync::{Mutex, RwLock};
use uuid::Uuid;

const MAX_SESSIONS: usize = 128;
const MAX_MESSAGES_PER_SESSION: usize = 40;
const MAX_SESSION_FILE_BYTES: u64 = 3 * 1024 * 1024;
const MAX_MESSAGE_BYTES: usize = 48_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub id: String,
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub affect: Option<Value>,
    #[serde(default)]
    pub feedback: Option<i8>,
    #[serde(default)]
    pub reasoning: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub updated_at_ms: u64,
    pub messages: Vec<StoredMessage>,
}

impl Conversation {
    pub fn push(&mut self, message: StoredMessage) {
        self.messages.push(message);
        if self.messages.len() > MAX_MESSAGES_PER_SESSION {
            let excess = self.messages.len() - MAX_MESSAGES_PER_SESSION;
            self.messages.drain(0..excess);
        }
    }
}

pub struct SessionStore {
    root: PathBuf,
    sessions: RwLock<HashMap<String, Arc<Mutex<Conversation>>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionError {
    InvalidId,
    NotFound,
    CapacityReached,
    InvalidStoredData,
    StorageFailure,
}

impl SessionStore {
    pub fn load(root: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let mut sessions = HashMap::new();

        for entry in fs::read_dir(&root)? {
            if sessions.len() >= MAX_SESSIONS {
                break;
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) != Some("json") {
                continue;
            }
            let metadata = match entry.metadata() {
                Ok(metadata) if metadata.len() <= MAX_SESSION_FILE_BYTES => metadata,
                _ => continue,
            };
            let _ = metadata;
            let id = match path.file_stem().and_then(|value| value.to_str()) {
                Some(id) => match Uuid::parse_str(id) {
                    Ok(uuid) => uuid.to_string(),
                    Err(_) => continue,
                },
                None => continue,
            };
            let bytes = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(_) => continue,
            };
            let mut conversation: Conversation = match serde_json::from_slice(&bytes) {
                Ok(conversation) => conversation,
                Err(_) => continue,
            };
            if conversation.id != id || !valid_messages(&conversation.messages) {
                continue;
            }
            conversation.messages.truncate(MAX_MESSAGES_PER_SESSION);
            sessions.insert(id, Arc::new(Mutex::new(conversation)));
        }

        Ok(Self {
            root,
            sessions: RwLock::new(sessions),
        })
    }

    pub async fn get_or_create(
        &self,
        requested_id: Option<&str>,
    ) -> Result<(String, Arc<Mutex<Conversation>>), SessionError> {
        if let Some(requested_id) = requested_id {
            let id = Uuid::parse_str(requested_id)
                .map_err(|_| SessionError::InvalidId)?
                .to_string();
            return self
                .sessions
                .read()
                .await
                .get(&id)
                .cloned()
                .map(|session| (id, session))
                .ok_or(SessionError::NotFound);
        }

        let mut sessions = self.sessions.write().await;
        if sessions.len() >= MAX_SESSIONS {
            return Err(SessionError::CapacityReached);
        }
        let id = Uuid::new_v4().to_string();
        let conversation = Conversation {
            id: id.clone(),
            updated_at_ms: now_ms(),
            messages: Vec::new(),
        };
        let session = Arc::new(Mutex::new(conversation));
        sessions.insert(id.clone(), session.clone());
        Ok((id, session))
    }

    pub async fn get(&self, requested_id: &str) -> Result<Arc<Mutex<Conversation>>, SessionError> {
        let id = Uuid::parse_str(requested_id)
            .map_err(|_| SessionError::InvalidId)?
            .to_string();
        self.sessions
            .read()
            .await
            .get(&id)
            .cloned()
            .ok_or(SessionError::NotFound)
    }

    pub async fn persist(&self, conversation: &Conversation) -> Result<(), SessionError> {
        let id = Uuid::parse_str(&conversation.id)
            .map_err(|_| SessionError::InvalidId)?
            .to_string();
        if id != conversation.id || !valid_messages(&conversation.messages) {
            return Err(SessionError::InvalidStoredData);
        }
        let bytes = serde_json::to_vec(conversation).map_err(|_| SessionError::StorageFailure)?;
        if bytes.len() as u64 > MAX_SESSION_FILE_BYTES {
            return Err(SessionError::InvalidStoredData);
        }

        let destination = self.root.join(format!("{id}.json"));
        let temporary = self.root.join(format!("{id}.json.tmp"));
        let mut file = tokio::fs::File::create(&temporary)
            .await
            .map_err(|_| SessionError::StorageFailure)?;
        file.write_all(&bytes)
            .await
            .map_err(|_| SessionError::StorageFailure)?;
        file.sync_all()
            .await
            .map_err(|_| SessionError::StorageFailure)?;
        drop(file);
        tokio::fs::rename(&temporary, &destination)
            .await
            .map_err(|_| SessionError::StorageFailure)?;
        Ok(())
    }
}

fn valid_messages(messages: &[StoredMessage]) -> bool {
    messages.len() <= MAX_MESSAGES_PER_SESSION
        && messages.iter().all(|message| {
            matches!(message.role.as_str(), "user" | "assistant")
                && !message.id.is_empty()
                && message.id.len() <= 64
                && message.content.len() <= MAX_MESSAGE_BYTES
                && !message.content.contains('\0')
                && matches!(message.feedback, None | Some(-1) | Some(1))
                && message.reasoning.as_ref().map_or(true, |value| {
                    serde_json::to_vec(value).is_ok_and(|bytes| bytes.len() <= 2048)
                })
        })
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn conversation_is_written_and_can_be_reopened() {
        let root = std::env::temp_dir().join(format!("ego-sessions-{}", Uuid::new_v4()));
        let store = SessionStore::load(&root).unwrap();
        let (id, session) = store.get_or_create(None).await.unwrap();
        {
            let mut conversation = session.lock().await;
            conversation.push(StoredMessage {
                id: Uuid::new_v4().to_string(),
                role: "user".into(),
                content: "hello".into(),
                affect: None,
                feedback: None,
                reasoning: None,
            });
            store.persist(&conversation).await.unwrap();
        }

        let reopened = SessionStore::load(&root).unwrap();
        let conversation = reopened.get(&id).await.unwrap();
        assert_eq!(conversation.lock().await.messages.len(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_invalid_feedback_values_and_roles() {
        let message = StoredMessage {
            id: "message-1".into(),
            role: "system".into(),
            content: "not allowed".into(),
            affect: None,
            feedback: Some(0),
            reasoning: None,
        };
        assert!(!valid_messages(&[message]));
    }
}
