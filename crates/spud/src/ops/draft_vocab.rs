//! Bounded candidate IDs for an indexed draft head. Callers supply the
//! tokenizer, compulsory rows and device budget. No model or task lookup.
use anyhow::{Result, ensure};
use std::collections::{BTreeSet, VecDeque};

#[derive(Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Coverage {
    pub core: usize,
    pub required: usize,
    pub syntax: usize,
    pub code: usize,
    pub context: usize,
    pub from_code_sample: usize,
    pub aliases: usize,
    pub uploads: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Syntax,
    Code,
    Other,
}

fn classify(bytes: &[u8]) -> Class {
    if !bytes.is_empty()
        && bytes
            .iter()
            .all(|c| c.is_ascii_whitespace() || c.is_ascii_punctuation())
    {
        return Class::Syntax;
    }
    let word = bytes.trim_ascii();
    if word.iter().any(u8::is_ascii_alphabetic)
        && (word.contains(&b'_')
            || matches!(word.first(), Some(b'.' | b'/' | b'\\'))
            || word
                .windows(2)
                .any(|p| p[0].is_ascii_lowercase() && p[1].is_ascii_uppercase()))
    {
        Class::Code
    } else {
        Class::Other
    }
}

/// Static IDs are sorted once per load. A bounded ring adds new identifiers
/// from the prompt and confirmed continuation. Only changed tables upload.
pub(crate) struct Composer {
    end: u32,
    fixed: Vec<u32>,
    room: usize,
    aliases: Vec<(u32, u32)>,
    related: BTreeSet<u32>,
    seen: usize,
    recent: VecDeque<u32>,
    ids: Vec<u32>,
    pub coverage: Coverage,
}

impl Composer {
    pub fn new(
        core: usize,
        vocab: usize,
        capacity: usize,
        required: impl Iterator<Item = u32>,
        sample: &[u32],
        piece: impl Fn(u32) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        ensure!(core != 0 && core.is_multiple_of(4) && core < vocab && vocab <= u32::MAX as usize);
        ensure!(capacity.is_multiple_of(4) && capacity >= 4 && capacity <= vocab - core);
        let mut fixed: BTreeSet<u32> = required.collect();
        ensure!(
            !fixed.is_empty()
                && fixed.len() < capacity
                && fixed
                    .iter()
                    .all(|&id| (core..vocab).contains(&(id as usize)))
        );
        let mut coverage = Coverage {
            core,
            required: fixed.len(),
            ..Default::default()
        };
        // Keep at least a quarter of the table for the actual request.
        // Token ID order is a deterministic BPE-rank heuristic, not frequency.
        let limit = (capacity - fixed.len()) / 3;
        // Optional code corpus is already tokenized by this model. Use a
        // deterministic tie break and reserve separate syntax/context space.
        let mut counts = std::collections::BTreeMap::new();
        for &id in sample {
            if (core..vocab).contains(&(id as usize)) && !fixed.contains(&id) {
                *counts.entry(id).or_insert(0usize) += 1;
            }
        }
        let mut ranked = counts.into_iter().collect::<Vec<_>>();
        ranked.sort_unstable_by_key(|&(id, n)| (std::cmp::Reverse(n), id));
        for (id, _) in ranked {
            let word = piece(id)?;
            if classify(&word) == Class::Syntax && coverage.syntax < limit {
                coverage.syntax += 1;
            } else if word.is_ascii()
                && word.iter().any(u8::is_ascii_alphabetic)
                && coverage.code < limit
            {
                coverage.code += 1;
            } else {
                continue;
            }
            fixed.insert(id);
            coverage.from_code_sample += 1;
            if coverage.syntax == limit && coverage.code == limit {
                break;
            }
        }
        for id in core as u32..vocab as u32 {
            if fixed.contains(&id) {
                continue;
            }
            match classify(&piece(id)?) {
                Class::Syntax if coverage.syntax < limit => coverage.syntax += 1,
                Class::Code if coverage.code < limit => coverage.code += 1,
                _ => continue,
            }
            fixed.insert(id);
            if coverage.syntax == limit && coverage.code == limit {
                break;
            }
        }
        let room = capacity - fixed.len();
        Ok(Self {
            end: vocab as u32,
            fixed: fixed.into_iter().collect(),
            room,
            aliases: Vec::new(),
            related: BTreeSet::new(),
            seen: 0,
            recent: VecDeque::with_capacity(room),
            ids: Vec::with_capacity(capacity),
            coverage,
        })
    }

    /// Match identifier fragments differing only by case, whitespace or
    /// access punctuation. Persist the adjacency list, never a prompt.
    pub fn with_aliases(mut self, piece: impl Fn(u32) -> Result<Vec<u8>>) -> Result<Self> {
        let mut groups = std::collections::HashMap::<Vec<u8>, Vec<u32>>::new();
        for id in 0..self.end {
            let raw = piece(id)?;
            let word = raw.trim_ascii();
            let word = match word.first() {
                Some(b'.' | b'_' | b'/' | b'-') => &word[1..],
                _ => word,
            };
            if word.len() >= 3 && word.iter().all(u8::is_ascii_alphanumeric) {
                groups
                    .entry(word.to_ascii_lowercase())
                    .or_default()
                    .push(id);
            }
        }
        for ids in groups
            .into_values()
            .filter(|v| v.len() > 1 && v.len() <= 32)
        {
            for &to in &ids {
                if (to as usize) >= self.coverage.core && self.fixed.binary_search(&to).is_err() {
                    self.aliases
                        .extend(ids.iter().filter(|&&v| v != to).map(|&from| (from, to)));
                }
            }
        }
        self.aliases.sort_unstable();
        Ok(self)
    }

    pub fn reset(&mut self) {
        self.recent.clear();
        self.related.clear();
        self.coverage.aliases = 0;
        self.seen = 0;
        self.ids.clear();
        self.coverage.context = 0;
        self.coverage.uploads = 0;
        self.coverage.bytes = 0;
    }

    pub fn contains(&self, id: u32) -> bool {
        (id as usize) < self.coverage.core || self.ids.binary_search(&id).is_ok()
    }

    pub fn update(&mut self, history: &[u32]) -> Option<&[u32]> {
        if self.seen > history.len() {
            self.reset();
        }
        let mut changed = self.ids.is_empty();
        // Bound initial scanning even for very long prompts.
        let start = self.seen.max(history.len().saturating_sub(8192));
        // Expand the initial request once. Exact committed IDs can
        // displace these suggestions, never the other way around.
        if changed && !self.aliases.is_empty() {
            for &id in history[start..].iter().rev() {
                let first = self.aliases.partition_point(|&(src, _)| src < id);
                for &(_, to) in self.aliases[first..]
                    .iter()
                    .take_while(|&&(src, _)| src == id)
                {
                    self.related.insert(to);
                }
                if self.related.len() >= self.room {
                    break;
                }
            }
        }
        for &id in &history[start..] {
            if id >= self.end
                || (id as usize) < self.coverage.core
                || self.fixed.binary_search(&id).is_ok()
                || self.recent.contains(&id)
            {
                continue;
            }
            if self.recent.len() == self.room {
                self.recent.pop_front();
            }
            self.recent.push_back(id);
            changed = true;
        }
        self.seen = history.len();
        if !changed {
            return None;
        }
        self.ids.clear();
        self.ids.extend_from_slice(&self.fixed);
        self.ids.extend(&self.recent);
        let remaining = self.room - self.recent.len();
        self.ids.extend(
            self.related
                .iter()
                .filter(|id| !self.recent.contains(id))
                .take(remaining),
        );
        self.coverage.aliases = self.ids.len() - self.fixed.len() - self.recent.len();
        self.ids.sort_unstable();
        self.coverage.context = self.recent.len();
        self.ids.resize(
            self.ids.len().next_multiple_of(4),
            *self.ids.last().unwrap(),
        );
        self.coverage.uploads += 1;
        self.coverage.bytes += self.ids.len() * 4;
        Some(&self.ids)
    }

    pub fn rows(&self) -> usize {
        self.ids.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn syntax_and_names() {
        for word in ["\n  ", "});", " ::", "[]"] {
            assert_eq!(classify(word.as_bytes()), Class::Syntax)
        }
        for word in [" snake_case", ".field", "readValue", "/path"] {
            assert_eq!(classify(word.as_bytes()), Class::Code)
        }
        for word in ["", " reset", "42", "排程"] {
            assert_eq!(classify(word.as_bytes()), Class::Other)
        }
    }
    #[test]
    fn bounded_index_preserves_order_resets_and_keeps_controls() -> Result<()> {
        let mut c = Composer::new(8, 64, 12, [63, 62, 63].into_iter(), &[], |i| {
            Ok(match i % 3 {
                0 => b">>".to_vec(),
                1 => b"_test".to_vec(),
                _ => b"word".to_vec(),
            })
        })?;
        let ids = c.update(&[0, 1, 58, 58, 63, 78]).unwrap();
        assert_eq!(ids.len(), 12);
        assert_eq!(&ids[6..], &[58, 62, 63, 63, 63, 63]);
        assert_eq!(c.coverage.context, 1);
        assert!(c.update(&[0, 1, 58, 58, 63, 78, 58]).is_none());
        assert!(
            c.update(&[0, 1, 58, 58, 63, 78, 58, 52, 53, 54, 55])
                .is_some()
        );
        assert!(!c.contains(58) && c.contains(63) && c.contains(55));
        c.reset();
        assert!(c.update(&[1]).is_some());
        assert!(!c.contains(55));
        assert_eq!(c.coverage.context, 0);
        assert_eq!(c.coverage.uploads, 1);
        Ok(())
    }
    #[test]
    fn mixed_rankings_preserve_compulsory_and_actual_context() -> Result<()> {
        let piece = |i| {
            Ok(match i {
                3 => b"UserName".to_vec(),
                25 => b".username".to_vec(),
                24 => b"_UserName".to_vec(),
                8 => b";".to_vec(),
                _ => b"other".to_vec(),
            })
        };
        let mut c = Composer::new(
            8,
            32,
            8,
            [31].into_iter(),
            &[9, 10, 10, 11, 11, 11, 3, 31],
            piece,
        )?
        .with_aliases(piece)?;
        c.update(&[3]);
        assert!(c.contains(10) && c.contains(11) && !c.contains(9) && c.contains(31));
        assert_eq!(c.coverage.from_code_sample, 2);
        assert_eq!(c.coverage.aliases, 2);
        c.update(&[3, 12, 13, 14, 15, 16]);
        assert_eq!(c.coverage.aliases, 0);
        assert!(c.rows() <= 8 && c.contains(16) && c.contains(31));
        c.update(&[8]);
        assert!(!c.contains(25) && !c.contains(16));
        Ok(())
    }
    #[test]
    fn reject_invalid_capacity_and_id() {
        for (prefix, cap, id) in [(3, 4, 60), (8, 5, 60), (8, 4, 64), (8, 4, 7)] {
            assert!(
                Composer::new(prefix, 64, cap, std::iter::once(id), &[], |_| Ok(vec![])).is_err()
            );
        }
    }
}
