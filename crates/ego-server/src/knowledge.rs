//! Evidence-aware, local knowledge consolidation for AOI.
//! User statements are stored as attributed candidates, never silently promoted to verified truth.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const SCHEMA: u16 = 2;
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_RECORDS: usize = 8_192;
const MAX_EVIDENCE: usize = 8;
const MAX_TEXT: usize = 2_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicStatus {
    Candidate,
    Reinforced,
    Disputed,
    Rejected,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    UserStatement,
    DerivedInference,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evidence {
    pub kind: EvidenceKind,
    pub source_id: String,
    pub quote: String,
    /// Polarity of the proposition carried by this evidence.
    /// None is retained for records written by schema v1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposition_negated: Option<bool>,
    pub observed_at_ms: u64,
    pub reliability: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeRecord {
    pub key: String,
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub negated: bool,
    pub confidence: f32,
    pub status: EpistemicStatus,
    pub evidence: Vec<Evidence>,
    pub reinforcement_count: u32,
    pub contradiction_count: u32,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KnowledgeFile {
    schema: u16,
    records: Vec<KnowledgeRecord>,
}

pub struct KnowledgeStore {
    path: PathBuf,
    records: BTreeMap<String, KnowledgeRecord>,
}

impl KnowledgeStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let records = match fs::metadata(&path) {
            Ok(meta) => {
                if meta.len() > MAX_FILE_BYTES {
                    return Err("knowledge store exceeds size limit".into());
                }
                let bytes = fs::read(&path).map_err(|_| "cannot read knowledge store")?;
                let file: KnowledgeFile =
                    serde_json::from_slice(&bytes).map_err(|_| "knowledge store is invalid")?;
                if (file.schema != 1 && file.schema != SCHEMA)
                    || file.records.len() > MAX_RECORDS
                    || file.records.iter().any(|r| !valid_record(r))
                {
                    return Err("knowledge store schema or records are invalid".into());
                }
                file.records
                    .into_iter()
                    .map(|r| (r.key.clone(), r))
                    .collect()
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(_) => return Err("cannot inspect knowledge store".into()),
        };
        Ok(Self { path, records })
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Integrates attributed propositions. Repeated messages reinforce a candidate;
    /// contradictory evidence marks the record disputed, never silently verified.
    pub fn integrate(
        &mut self,
        propositions: &[KnowledgeInput],
        source_id: &str,
        observed_at_ms: u64,
    ) -> Result<usize, String> {
        if source_id.is_empty() || source_id.len() > 96 {
            return Err("invalid knowledge source id".into());
        }
        let previous = self.records.clone();
        let mut changed = 0usize;
        for input in propositions.iter().take(64) {
            if !valid_input(input) {
                continue;
            }
            let key = fact_key(&input.subject, &input.relation, &input.object);
            let quote: String = input.evidence.chars().take(MAX_TEXT).collect();
            if let Some(existing) = self.records.get_mut(&key) {
                let duplicate = existing.evidence.iter().any(|e| {
                    e.source_id == source_id
                        && e.proposition_negated == Some(input.negated)
                        && e.quote == quote
                });
                if duplicate {
                    continue;
                }

                let source_seen = existing.evidence.iter().any(|e| e.source_id == source_id);
                let evidence = Evidence {
                    kind: if input.derived {
                        EvidenceKind::DerivedInference
                    } else {
                        EvidenceKind::UserStatement
                    },
                    source_id: source_id.to_owned(),
                    quote,
                    proposition_negated: Some(input.negated),
                    observed_at_ms,
                    reliability: if input.derived {
                        0.20
                    } else if existing.negated != input.negated {
                        0.35
                    } else {
                        0.45
                    },
                };

                if existing.negated != input.negated {
                    existing.status = EpistemicStatus::Disputed;
                    existing.contradiction_count = existing.contradiction_count.saturating_add(1);
                    existing.confidence = (existing.confidence * 0.75).clamp(0.0, 1.0);
                    existing.updated_at_ms = observed_at_ms;
                    push_bounded_evidence(&mut existing.evidence, evidence);
                } else {
                    if !source_seen && !input.derived {
                        existing.reinforcement_count =
                            existing.reinforcement_count.saturating_add(1);
                    }
                    push_bounded_evidence(&mut existing.evidence, evidence);
                    if !input.derived
                        && existing.status == EpistemicStatus::Candidate
                        && existing.reinforcement_count >= 2
                    {
                        existing.status = EpistemicStatus::Reinforced;
                        existing.confidence = (existing.confidence + 0.08).min(0.75);
                    }
                    existing.updated_at_ms = observed_at_ms;
                }
                changed += 1;
                continue;
            }
            let record = KnowledgeRecord {
                key: key.clone(),
                subject: input.subject.clone(),
                relation: input.relation.clone(),
                object: input.object.clone(),
                negated: input.negated,
                confidence: 0.35,
                status: EpistemicStatus::Candidate,
                evidence: vec![Evidence {
                    kind: if input.derived {
                        EvidenceKind::DerivedInference
                    } else {
                        EvidenceKind::UserStatement
                    },
                    source_id: source_id.to_owned(),
                    quote,
                    proposition_negated: Some(input.negated),
                    observed_at_ms,
                    reliability: if input.derived { 0.20 } else { 0.35 },
                }],
                reinforcement_count: if input.derived { 0 } else { 1 },
                contradiction_count: 0,
                updated_at_ms: observed_at_ms,
            };
            self.records.insert(key, record);
            changed += 1;
        }
        while self.records.len() > MAX_RECORDS {
            if let Some(key) = self
                .records
                .iter()
                .min_by_key(|(_, r)| r.updated_at_ms)
                .map(|(k, _)| k.clone())
            {
                self.records.remove(&key);
            } else {
                break;
            }
        }
        if changed > 0 {
            if let Err(error) = self.persist() {
                self.records = previous;
                return Err(error);
            }
        }
        Ok(changed)
    }

    pub fn context_for(&self, query: &str, limit: usize) -> String {
        let mut terms: Vec<String> = query
            .split_whitespace()
            .map(normalize)
            .filter(|s| s.len() > 1)
            .collect();
        // Japanese text commonly has no whitespace; use bounded character n-grams
        // so local retrieval can match shared concepts without an external tokenizer.
        let compact = normalize(query);
        let chars: Vec<char> = compact.chars().collect();
        if terms.len() <= 1 && chars.len() >= 2 {
            for width in [3usize, 2usize] {
                if chars.len() < width {
                    continue;
                }
                for window in chars.windows(width).take(64) {
                    terms.push(window.iter().collect());
                }
            }
        }
        terms.sort();
        terms.dedup();
        let mut ranked: Vec<(&KnowledgeRecord, usize)> = self
            .records
            .values()
            .filter_map(|r| {
                if r.status == EpistemicStatus::Rejected {
                    return None;
                }
                let haystack = format!("{} {} {}", r.subject, r.relation, r.object).to_lowercase();
                let score = terms
                    .iter()
                    .filter(|term| haystack.contains(term.as_str()))
                    .count();
                (score > 0).then_some((r, score))
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.0.updated_at_ms.cmp(&a.0.updated_at_ms))
        });
        ranked
            .into_iter()
            .take(limit.min(12))
            .map(|(r, _)| {
                let supporting = r
                    .evidence
                    .iter()
                    .filter(|e| e.proposition_negated == Some(r.negated))
                    .count();
                let opposing = r
                    .evidence
                    .iter()
                    .filter(|e| e.proposition_negated == Some(!r.negated))
                    .count();
                let legacy_unknown = r.evidence.len().saturating_sub(supporting + opposing);
                format!(
                    "{} {} {}{} [status={:?}, confidence={:.2}, evidence={}, support={}, counter={}, legacy_unknown={}]",
                    r.subject,
                    r.relation,
                    r.object,
                    if r.negated { " (否定)" } else { "" },
                    r.status,
                    r.confidence,
                    r.evidence.len(),
                    supporting,
                    opposing,
                    legacy_unknown
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn persist(&self) -> Result<(), String> {
        let file = KnowledgeFile {
            schema: SCHEMA,
            records: self.records.values().cloned().collect(),
        };
        let bytes = serde_json::to_vec(&file).map_err(|_| "cannot serialize knowledge store")?;
        if bytes.len() as u64 > MAX_FILE_BYTES {
            return Err("knowledge store exceeds size limit".into());
        }
        let temp = self.path.with_extension("tmp");
        fs::write(&temp, bytes).map_err(|_| "cannot write knowledge store")?;
        fs::rename(&temp, &self.path).map_err(|_| "cannot commit knowledge store".to_owned())
    }
}

fn push_bounded_evidence(evidence: &mut Vec<Evidence>, incoming: Evidence) {
    if evidence.len() < MAX_EVIDENCE {
        evidence.push(incoming);
        return;
    }

    // When the cap is reached, preserve at least one evidence item for a
    // newly observed polarity rather than allowing older same-polarity items
    // to erase the fact that contradictory evidence exists.
    let has_polarity = evidence
        .iter()
        .any(|item| item.proposition_negated == incoming.proposition_negated);
    if has_polarity {
        return;
    }

    if let Some((index, _)) = evidence
        .iter()
        .enumerate()
        .filter(|(_, item)| item.proposition_negated != incoming.proposition_negated)
        .min_by(|(_, left), (_, right)| {
            left.reliability
                .total_cmp(&right.reliability)
                .then_with(|| left.observed_at_ms.cmp(&right.observed_at_ms))
        })
    {
        evidence[index] = incoming;
    }
}

#[derive(Debug, Clone)]
pub struct KnowledgeInput {
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub negated: bool,
    pub evidence: String,
    pub derived: bool,
}

fn valid_input(input: &KnowledgeInput) -> bool {
    [
        &input.subject,
        &input.relation,
        &input.object,
        &input.evidence,
    ]
    .iter()
    .all(|s| !s.trim().is_empty() && s.len() <= MAX_TEXT && !s.chars().any(char::is_control))
}

fn valid_record(record: &KnowledgeRecord) -> bool {
    !record.key.is_empty()
        && record.key.len() <= MAX_TEXT * 3
        && [&record.subject, &record.relation, &record.object]
            .iter()
            .all(|s| !s.trim().is_empty() && s.len() <= MAX_TEXT)
        && record.confidence.is_finite()
        && (0.0..=1.0).contains(&record.confidence)
        && record.evidence.len() <= MAX_EVIDENCE
        && record.evidence.iter().all(|e| {
            !e.source_id.is_empty()
                && e.source_id.len() <= 96
                && e.quote.len() <= MAX_TEXT
                && e.reliability.is_finite()
                && (0.0..=1.0).contains(&e.reliability)
        })
}

fn fact_key(subject: &str, relation: &str, object: &str) -> String {
    format!(
        "{}|{}|{}",
        normalize(subject),
        normalize(relation),
        normalize(object)
    )
}

fn normalize(value: &str) -> String {
    value
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knowledge_requires_evidence_and_marks_conflicts() {
        let path = std::env::temp_dir().join(format!("aoi-knowledge-{}.json", std::process::id()));
        let _ = fs::remove_file(&path);
        let mut store = KnowledgeStore::open(&path).unwrap();
        let fact = KnowledgeInput {
            subject: "earth".into(),
            relation: "shape".into(),
            object: "round".into(),
            negated: false,
            evidence: "Earth is round".into(),
            derived: false,
        };
        assert_eq!(
            store
                .integrate(std::slice::from_ref(&fact), "source-a", 1)
                .unwrap(),
            1
        );
        let opposite = KnowledgeInput {
            negated: true,
            evidence: "contrary claim".into(),
            ..fact
        };
        store.integrate(&[opposite], "source-b", 2).unwrap();
        assert_eq!(
            store.records.values().next().unwrap().status,
            EpistemicStatus::Disputed
        );
        let reopened = KnowledgeStore::open(&path).unwrap();
        assert_eq!(reopened.len(), 1);
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn duplicate_evidence_is_idempotent_but_same_source_conflict_is_retained() {
        let path = std::env::temp_dir().join(format!(
            "aoi-knowledge-conflict-{}.json",
            std::process::id()
        ));
        let _ = fs::remove_file(&path);
        let mut store = KnowledgeStore::open(&path).unwrap();
        let base = KnowledgeInput {
            subject: "AOI".into(),
            relation: "uses".into(),
            object: "external API".into(),
            negated: true,
            evidence: "AOI does not use an external API".into(),
            derived: false,
        };
        store
            .integrate(std::slice::from_ref(&base), "same-turn", 1)
            .unwrap();
        store
            .integrate(std::slice::from_ref(&base), "same-turn", 2)
            .unwrap();
        let counter = KnowledgeInput {
            negated: false,
            evidence: "AOI uses an external API".into(),
            ..base
        };
        store
            .integrate(std::slice::from_ref(&counter), "same-turn", 3)
            .unwrap();
        store.integrate(&[counter], "same-turn", 4).unwrap();

        let record = store.records.values().next().unwrap();
        assert_eq!(record.status, EpistemicStatus::Disputed);
        assert_eq!(record.contradiction_count, 1);
        assert_eq!(record.evidence.len(), 2);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_v1_records_remain_readable_without_inventing_polarity() {
        let path =
            std::env::temp_dir().join(format!("aoi-knowledge-v1-{}.json", std::process::id()));
        let _ = fs::remove_file(&path);
        let legacy = r#"{
            "schema":1,
            "records":[{
                "key":"earth|shape|round",
                "subject":"earth",
                "relation":"shape",
                "object":"round",
                "negated":false,
                "confidence":0.35,
                "status":"candidate",
                "evidence":[{
                    "kind":"user_statement",
                    "source_id":"legacy-source",
                    "quote":"Earth is round",
                    "observed_at_ms":1,
                    "reliability":0.35
                }],
                "reinforcement_count":1,
                "contradiction_count":0,
                "updated_at_ms":1
            }]
        }"#;
        fs::write(&path, legacy).unwrap();
        let store = KnowledgeStore::open(&path).unwrap();
        let evidence = &store.records.values().next().unwrap().evidence[0];
        assert_eq!(evidence.proposition_negated, None);
        fs::remove_file(path).unwrap();
    }
}
