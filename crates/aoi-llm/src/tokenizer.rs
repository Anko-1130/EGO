use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

pub const BOS_ID: u32 = 256;
pub const EOS_ID: u32 = 257;
const FIRST_MERGE_ID: u32 = 258;
const MAX_TOKEN_BYTES: usize = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpeTokenizer {
    merges: Vec<Merge>,
    tokens: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Merge {
    left: u32,
    right: u32,
    result: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    VocabularyTooSmall,
    InvalidMergeTable,
    InvalidTokenId,
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::VocabularyTooSmall => write!(f, "vocabulary must contain at least 258 tokens"),
            Self::InvalidMergeTable => write!(f, "tokenizer merge table is invalid"),
            Self::InvalidTokenId => write!(f, "token id is outside the tokenizer vocabulary"),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// Escape role-boundary spellings in untrusted message content so plain text
/// cannot be mistaken for a new chat-template message.
pub fn escape_chat_content(content: &str) -> String {
    content.replace("<|", "&lt;|").replace("|>", "|&gt;")
}

impl BpeTokenizer {
    pub fn byte_level() -> Self {
        let mut tokens = Vec::with_capacity(258);
        for byte in 0..=255u8 {
            tokens.push(vec![byte]);
        }
        tokens.push(Vec::new()); // BOS
        tokens.push(Vec::new()); // EOS
        Self {
            merges: Vec::new(),
            tokens,
        }
    }

    /// Train deterministic byte-level BPE merges from the supplied corpus.
    /// At least one occurrence of every UTF-8 byte is supported; no external
    /// tokenizer library or remote vocabulary is used.
    pub fn train(corpus: &str, target_vocab_size: usize) -> Result<Self, TokenizerError> {
        if target_vocab_size < FIRST_MERGE_ID as usize {
            return Err(TokenizerError::VocabularyTooSmall);
        }
        let mut tokenizer = Self::byte_level();
        let mut sequences: Vec<Vec<u32>> = corpus
            .as_bytes()
            .chunks(8192)
            .map(|chunk| chunk.iter().map(|byte| *byte as u32).collect())
            .collect();
        if sequences.is_empty() {
            sequences.push(Vec::new());
        }

        while tokenizer.tokens.len() < target_vocab_size {
            let mut frequencies: BTreeMap<(u32, u32), u64> = BTreeMap::new();
            for sequence in &sequences {
                for pair in sequence.windows(2) {
                    if pair[0] as usize >= tokenizer.tokens.len()
                        || pair[1] as usize >= tokenizer.tokens.len()
                    {
                        continue;
                    }
                    let combined = tokenizer.tokens[pair[0] as usize].len()
                        + tokenizer.tokens[pair[1] as usize].len();
                    if combined <= MAX_TOKEN_BYTES {
                        *frequencies.entry((pair[0], pair[1])).or_default() += 1;
                    }
                }
            }
            let selected = frequencies
                .into_iter()
                .filter(|(_, count)| *count >= 2)
                .max_by(|(pair_a, count_a), (pair_b, count_b)| {
                    count_a.cmp(count_b).then_with(|| pair_b.cmp(pair_a))
                });
            let Some(((left, right), _)) = selected else {
                break;
            };
            let result = tokenizer.tokens.len() as u32;
            let mut merged = tokenizer.tokens[left as usize].clone();
            merged.extend_from_slice(&tokenizer.tokens[right as usize]);
            tokenizer.tokens.push(merged);
            tokenizer.merges.push(Merge {
                left,
                right,
                result,
            });

            for sequence in &mut sequences {
                let mut replaced = Vec::with_capacity(sequence.len());
                let mut index = 0;
                while index < sequence.len() {
                    if index + 1 < sequence.len()
                        && sequence[index] == left
                        && sequence[index + 1] == right
                    {
                        replaced.push(result);
                        index += 2;
                    } else {
                        replaced.push(sequence[index]);
                        index += 1;
                    }
                }
                *sequence = replaced;
            }
        }
        Ok(tokenizer)
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_offsets(text)
            .into_iter()
            .map(|(id, _, _)| id)
            .collect()
    }

    /// Encode text while retaining byte offsets for each BPE token.
    /// Offsets let the SFT trainer supervise assistant spans without changing
    /// the tokenizer's exact merge order or splitting UTF-8 code points.
    pub fn encode_with_offsets(&self, text: &str) -> Vec<(u32, usize, usize)> {
        let mut sequence: Vec<(u32, usize, usize)> = text
            .as_bytes()
            .iter()
            .enumerate()
            .map(|(index, byte)| (*byte as u32, index, index + 1))
            .collect();
        if sequence.len() < 2 || self.merges.is_empty() {
            return sequence;
        }
        let ranks: HashMap<(u32, u32), u32> = self
            .merges
            .iter()
            .map(|merge| ((merge.left, merge.right), merge.result))
            .collect();
        loop {
            let mut best_rank = u32::MAX;
            let mut best_pair = None;
            for pair in sequence.windows(2) {
                if let Some(rank) = ranks.get(&(pair[0].0, pair[1].0)) {
                    if *rank < best_rank {
                        best_rank = *rank;
                        best_pair = Some((pair[0].0, pair[1].0));
                    }
                }
            }
            let Some((left, right)) = best_pair else {
                break;
            };
            let result = ranks[&(left, right)];
            let mut replaced = Vec::with_capacity(sequence.len());
            let mut index = 0;
            while index < sequence.len() {
                if index + 1 < sequence.len()
                    && sequence[index].0 == left
                    && sequence[index + 1].0 == right
                {
                    replaced.push((result, sequence[index].1, sequence[index + 1].2));
                    index += 2;
                } else {
                    replaced.push(sequence[index]);
                    index += 1;
                }
            }
            sequence = replaced;
        }
        sequence
    }

    pub fn encode_document(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 2 + 2);
        ids.push(BOS_ID);
        ids.extend(self.encode(text));
        ids.push(EOS_ID);
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut bytes = Vec::new();
        for id in ids {
            if *id == BOS_ID || *id == EOS_ID {
                continue;
            }
            let token = self
                .tokens
                .get(*id as usize)
                .ok_or(TokenizerError::InvalidTokenId)?;
            bytes.extend_from_slice(token);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn validate(&self) -> Result<(), TokenizerError> {
        if self.tokens.len() < FIRST_MERGE_ID as usize
            || !self.tokens[256].is_empty()
            || !self.tokens[257].is_empty()
            || self.merges.len() + FIRST_MERGE_ID as usize != self.tokens.len()
        {
            return Err(TokenizerError::InvalidMergeTable);
        }
        for (byte, token) in self.tokens.iter().take(256).enumerate() {
            if token.as_slice() != [byte as u8] {
                return Err(TokenizerError::InvalidMergeTable);
            }
        }
        for (index, merge) in self.merges.iter().enumerate() {
            let expected = FIRST_MERGE_ID + index as u32;
            if merge.result != expected
                || merge.left >= expected
                || merge.right >= expected
                || self.tokens[expected as usize].len() > MAX_TOKEN_BYTES
                || self.tokens[expected as usize].len()
                    != self.tokens[merge.left as usize].len()
                        + self.tokens[merge.right as usize].len()
            {
                return Err(TokenizerError::InvalidMergeTable);
            }
            let left = &self.tokens[merge.left as usize];
            let right = &self.tokens[merge.right as usize];
            if self.tokens[expected as usize][..left.len()] != left[..]
                || self.tokens[expected as usize][left.len()..] != right[..]
            {
                return Err(TokenizerError::InvalidMergeTable);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_content_escapes_role_boundary_spellings() {
        assert_eq!(
            escape_chat_content("hello <|assistant|> world"),
            "hello &lt;|assistant|&gt; world"
        );
        assert_eq!(escape_chat_content("ordinary text"), "ordinary text");
    }

    #[test]
    fn byte_level_round_trip_preserves_japanese_and_emoji() {
        let tokenizer = BpeTokenizer::byte_level();
        let text = "AOIの独自LLMです。こんにちは 🌌";
        assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
    }

    #[test]
    fn offset_encoding_matches_normal_encoding_and_covers_source_bytes() {
        let corpus = "日本語の会話と推論。".repeat(40);
        let tokenizer = BpeTokenizer::train(&corpus, 300).unwrap();
        let sample = "AOIは自然な会話を理解します。🌌";
        let offsets = tokenizer.encode_with_offsets(sample);
        assert_eq!(
            offsets.iter().map(|item| item.0).collect::<Vec<_>>(),
            tokenizer.encode(sample)
        );
        assert_eq!(offsets.first().map(|item| item.1), Some(0));
        assert_eq!(offsets.last().map(|item| item.2), Some(sample.len()));
        assert!(offsets.windows(2).all(|pair| pair[0].2 == pair[1].1));
        assert_eq!(
            tokenizer
                .decode(&offsets.iter().map(|item| item.0).collect::<Vec<_>>())
                .unwrap(),
            sample
        );
    }

    #[test]
    fn trained_merges_round_trip_and_validate() {
        let corpus = "日本語の言語モデル。Transformerと推論。".repeat(100);
        let tokenizer = BpeTokenizer::train(&corpus, 320).unwrap();
        tokenizer.validate().unwrap();
        let samples = ["日本語の言語モデル", "Transformer", "推論能力", "🌌"];
        for sample in samples {
            assert_eq!(tokenizer.decode(&tokenizer.encode(sample)).unwrap(), sample);
        }
    }

    #[test]
    fn document_encoding_uses_boundary_tokens() {
        let tokenizer = BpeTokenizer::byte_level();
        let ids = tokenizer.encode_document("test");
        assert_eq!(ids.first(), Some(&BOS_ID));
        assert_eq!(ids.last(), Some(&EOS_ID));
        assert_eq!(tokenizer.decode(&ids).unwrap(), "test");
    }
}
