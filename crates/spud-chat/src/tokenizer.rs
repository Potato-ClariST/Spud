//! Plain text. Only the chat encoder or explicit token IDs introduce controls.
use anyhow::{Context, Result, ensure};
use regex::Regex;
use spud_format::graph::Assets;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    sync::LazyLock,
};

const MAX_WORD_BYTES: usize = 64 * 1024;
const TEXT: usize = 248044;
type Ranks = HashMap<Vec<u8>, u32>;

fn bytes(token: &str) -> Result<Vec<u8>> {
    static ALPHABET: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
        let mut escape = 256..;
        (0..=255u8)
            .map(|b| {
                let id = match b {
                    33..=126 | 161..=172 | 174..=255 => b as u32,
                    _ => escape.next().unwrap(),
                };
                (char::from_u32(id).unwrap(), b)
            })
            .collect()
    });
    token
        .chars()
        .map(|c| ALPHABET.get(&c).copied().context("invalid byte alphabet"))
        .collect()
}

pub fn piece(assets: &Assets, id: u32) -> Result<Vec<u8>> {
    let s = assets.get("tokens").context("missing tokens")?[id as usize]
        .as_str()
        .context("token")?;
    if assets.get("pre").is_some_and(|v| v == "qwen4") && (id as usize) < TEXT
        || !assets.get("pre").is_some_and(|v| v == "qwen4")
            && assets.get("token_type").is_none_or(|t| t[id as usize] == 1)
    {
        bytes(s)
    } else {
        Ok(s.as_bytes().to_vec())
    }
}

#[derive(Clone, Copy)]
enum Pre {
    Qwen4,
    Llama4,
    TekkenNum3,
    Gpt2,
    ChatMl,
}
#[cfg(test)]
fn split(text: &str, emit: impl FnMut(&str)) {
    split_with(Pre::Qwen4, text, emit)
}
fn split_with(pre: Pre, mut text: &str, mut emit: impl FnMut(&str)) {
    // Qwen4 tokenizer-compat pre-tokenizer. Implement the final whitespace
    // lookahead explicitly since regex uses a finite automaton.
    static RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
        r"\A(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|(?P<ws>\s+))"
    ).unwrap()
    });
    static GPT2: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"\A(?:'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|(?P<ws>\s+))",
        )
        .unwrap()
    });
    static CHATML: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\A(?:[^\s\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|(?P<ws>\s+))")
            .unwrap()
    });
    static LLAMA4: LazyLock<Regex> = LazyLock::new(|| {
        let upper = r"[[\p{L}\p{M}]--[a-z]]";
        let lower = r"[[\p{L}\p{M}]--[A-Z]]";
        Regex::new(&format!(r"\A(?:[^\r\n\p{{L}}\p{{N}}]?(?:{upper}*{lower}+|{upper}+{lower}*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|(?P<ws>\s+))")).unwrap()
    });
    static TEKKEN_NUM3: LazyLock<Regex> = LazyLock::new(|| {
        let upper = r"[[\p{L}\p{M}]--[a-z]]";
        let lower = r"[[\p{L}\p{M}]--[A-Z]]";
        Regex::new(&format!(r"\A(?:[^\r\n\p{{L}}\p{{N}}]?(?:{upper}*{lower}+|{upper}+{lower}*)|(?P<num>\p{{N}}+)| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|(?P<ws>\s+))")).unwrap()
    });
    let re = match pre {
        Pre::Llama4 => &LLAMA4,
        Pre::TekkenNum3 => &TEKKEN_NUM3,
        Pre::Qwen4 => &RE,
        Pre::Gpt2 => &GPT2,
        Pre::ChatMl => &CHATML,
    };
    while !text.is_empty() {
        let m = re.captures(text).expect("exhaustive split");
        let mut end = m[0].len();
        if end < text.len() && m.name("ws").is_some() {
            let last = m[0].char_indices().next_back().unwrap().0;
            if last != 0 {
                end = last;
            }
        }
        if matches!(pre, Pre::TekkenNum3) && m.name("num").is_some() {
            // Right-aligned groups of 3 digits matching LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3.
            let num = &text[..end];
            let starts: Vec<usize> = num.char_indices().map(|(i, _)| i).collect();
            let total = starts.len();
            let mut idx = 0;
            let first = match total % 3 {
                0 => 3,
                r => r,
            };
            while idx < total {
                let take = if idx == 0 { first } else { 3 }.min(total - idx);
                let s = starts[idx];
                let e = if idx + take < total {
                    starts[idx + take]
                } else {
                    num.len()
                };
                emit(&num[s..e]);
                idx += take;
            }
        } else {
            emit(&text[..end]);
        }
        text = &text[end..];
    }
}

// The original byte BPE ranks are ordinary vocabulary IDs. The compatibility
// pair list omits some vocabulary entries. Preserve exact whole-piece matches.
type Merges = HashMap<(u32, u32), (usize, u32)>;
#[cfg(test)]
fn bpe(ranks: &Ranks, word: &[u8], out: &mut Vec<u32>) {
    merge(ranks, None, word, out)
}
fn merge(ranks: &Ranks, explicit: Option<&Merges>, word: &[u8], out: &mut Vec<u32>) {
    // Only hash bounded pieces. The pre-tokenizer supplies UTF-8, so
    // retreat from a continuation byte before splitting a long word.
    if word.len() > MAX_WORD_BYTES {
        let mut rest = word;
        while rest.len() > MAX_WORD_BYTES {
            let mut end = MAX_WORD_BYTES;
            while end > 0 && rest[end] & 0xc0 == 0x80 {
                end -= 1;
            }
            if end == 0 {
                end = MAX_WORD_BYTES;
            }
            merge(ranks, explicit, &rest[..end], out);
            rest = &rest[end..];
        }
        merge(ranks, explicit, rest, out);
        return;
    }
    if explicit.is_none()
        && let Some(&id) = ranks.get(word)
    {
        out.push(id);
        return;
    }
    let n = word.len();
    let mut next: Vec<_> = (1..=n).collect();
    let mut prev: Vec<_> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
    let mut pairs = BinaryHeap::new();
    let enqueue = |heap: &mut BinaryHeap<_>, links: &[usize], i| {
        if i < n && links[i] < n {
            let j = links[i];
            let rank = match explicit {
                Some(table) => table
                    .get(&(ranks[&word[i..j]], ranks[&word[j..links[j]]]))
                    .map(|v| v.0),
                None => ranks.get(&word[i..links[j]]).map(|&id| id as usize),
            };
            if let Some(rank) = rank {
                heap.push(Reverse((rank, i, j, links[j])));
            }
        }
    };
    for i in 0..n {
        enqueue(&mut pairs, &next, i);
    }
    while let Some(Reverse((_, i, j, end))) = pairs.pop() {
        if next[i] != j || next[j] != end {
            continue;
        }
        next[i] = end;
        next[j] = n;
        prev[end] = i;
        enqueue(&mut pairs, &next, prev[i]);
        enqueue(&mut pairs, &next, i);
    }
    let mut i = 0;
    while i < n {
        out.push(ranks[&word[i..next[i]]]);
        i = next[i];
    }
}

pub struct Tokenizer {
    ranks: Ranks,
    merges: Option<Merges>,
    pre: Pre,
}
impl Tokenizer {
    pub fn new(assets: &Assets) -> Result<Self> {
        let pre = match assets.get("pre").and_then(|v| v.as_str()) {
            Some("qwen4") => Pre::Qwen4,
            Some("llama4") => Pre::Llama4,
            Some("tekken-num3") => Pre::TekkenNum3,
            Some("gpt2") => Pre::Gpt2,
            Some("chatml") => Pre::ChatMl,
            _ => anyhow::bail!("unsupported pre-tokenizer"),
        };
        let entries = assets
            .get("tokens")
            .and_then(|v| v.as_array())
            .context("missing vocabulary")?;
        let qwen = matches!(pre, Pre::Qwen4);
        let n = if qwen { TEXT } else { entries.len() };
        ensure!(n <= entries.len() && n <= u32::MAX as usize);
        let mut ranks = Ranks::with_capacity(n);
        let mut names = HashMap::with_capacity(n);
        for (i, v) in entries.iter().take(n).enumerate() {
            if !qwen && assets.get("token_type").is_some_and(|t| t[i] != 1) {
                continue;
            }
            let token = v.as_str().context("expected text vocabulary")?;
            let word = bytes(token)?;
            ensure!(
                !word.is_empty() && ranks.insert(word, i as u32).is_none(),
                "invalid BPE token {i}"
            );
            names.insert(token, i as u32);
        }
        ensure!(
            (0..=255).all(|b| ranks.contains_key([b].as_slice())),
            "incomplete BPE alphabet"
        );
        let list = assets
            .get("merges")
            .and_then(|v| v.as_array())
            .context("missing BPE merges")?;
        // Store compact IDs per rule while verifying priority. Most packs
        // need no pair hash table. Strictly increasing outputs imply a
        // unique pair because concatenation determines the output.
        let mut pairs = Vec::with_capacity(list.len());
        let mut output = String::new();
        let mut previous = None;
        let mut ordered = qwen && !list.is_empty();
        for v in list {
            let (l, h) = v
                .as_str()
                .and_then(|s| s.split_once(' '))
                .context("invalid BPE pair")?;
            let left = *names.get(l).context("unknown BPE left")?;
            let right = *names.get(h).context("unknown BPE right")?;
            output.clear();
            output.push_str(l);
            output.push_str(h);
            let id = *names.get(output.as_str()).context("unknown BPE output")?;
            pairs.push(((left, right), id));
            ordered &= previous.is_none_or(|last| id > last);
            previous = Some(id);
        }
        // The legacy Qwen vocabulary includes whole pieces omitted by the
        // compatibility pair list. Keep it only when merge priority agrees.
        let merges = if ordered {
            None
        } else {
            let mut table = Merges::with_capacity(pairs.len());
            for (rank, (pair, id)) in pairs.into_iter().enumerate() {
                ensure!(
                    table.insert(pair, (rank, id)).is_none(),
                    "duplicate BPE pair"
                );
            }
            Some(table)
        };
        Ok(Self { ranks, merges, pre })
    }
    pub fn append(&self, text: &str, out: &mut Vec<u32>) {
        split_with(self.pre, text, |word| {
            merge(&self.ranks, self.merges.as_ref(), word.as_bytes(), out)
        });
    }
}

pub fn encode(assets: &Assets, text: &str) -> Result<Vec<u32>> {
    let mut result = Vec::new();
    let tokenizer = Tokenizer::new(assets)?;
    if matches!(tokenizer.pre, Pre::TekkenNum3) {
        if assets.get("add_bos_token").is_some_and(|v| v == true) {
            result.push(
                assets
                    .get("bos_token_id")
                    .context("missing bos_token_id")?
                    .as_u64()
                    .context("BOS ID")?
                    .try_into()?,
            );
        }
        tokenizer.append(text, &mut result);
    } else if matches!(tokenizer.pre, Pre::Llama4) {
        use spud_format::families::muse;
        if assets.get("add_bos_token").is_some_and(|v| v == true) {
            result.push(muse::BOS);
        }
        tokenizer.append(text, &mut result);
    } else {
        tokenizer.append(text, &mut result);
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
