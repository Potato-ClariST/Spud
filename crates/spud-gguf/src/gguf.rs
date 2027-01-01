//! GGUF v2 or v3 little-endian directory reader. No seeks into tensor data.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use spud_format::layout::Encoding;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Read, Take},
};

pub type Metadata = BTreeMap<String, Value>;
pub const MAX_TENSORS: u64 = 8192;
const MAX_HEADER: u64 = 64 << 20;
const MAX_STR: u64 = 16 << 20;
pub(crate) const MAX_ITEMS: u64 = 2_000_000;

#[derive(Debug, Clone, serde::Serialize)]
pub struct Entry {
    pub name: String,
    pub dims: Vec<u64>,
    pub encoding: Encoding,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct Directory {
    pub version: u32,
    pub data_start: u64,
    pub file_bytes: u64,
    pub meta: Metadata,
    pub entries: Vec<Entry>,
}

pub fn encoding(id: u32) -> Result<Encoding> {
    use Encoding::*;
    Ok(match id {
        0 => F32,
        1 => F16,
        2 => Q4_0,
        3 => Q4_1,
        6 => Q5_0,
        7 => Q5_1,
        8 => Q8_0,
        10 => Q2_K,
        11 => Q3_K,
        12 => Q4_K,
        13 => Q5_K,
        14 => Q6_K,
        15 => Q8_K,
        16 => IQ2_XXS,
        17 => IQ2_XS,
        18 => IQ3_XXS,
        19 => IQ1_S,
        20 => IQ4_NL,
        21 => IQ3_S,
        22 => IQ2_S,
        23 => IQ4_XS,
        29 => IQ1_M,
        30 => BF16,
        34 => TQ1_0,
        35 => TQ2_0,
        39 => MXFP4,
        40 => NVFP4,
        41 => Q1_0,
        42 => Q2_0,
        _ => bail!("unsupported GGUF tensor type {id}"),
    })
}

struct Reader<R> {
    input: Take<R>,
    remaining: u64,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut raw = [0; N];
        self.input
            .read_exact(&mut raw)
            .context("truncated directory or header exceeds 64 MiB")?;
        Ok(raw)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self, max: u64) -> Result<String> {
        let n = self.u64()?;
        ensure!(
            n <= max && n <= self.input.limit(),
            "invalid string length {n}"
        );
        let mut raw = vec![0; n as usize];
        self.input.read_exact(&mut raw)?;
        String::from_utf8(raw).context("invalid UTF-8")
    }

    fn value(&mut self, ty: u32, depth: usize) -> Result<Value> {
        ensure!(depth <= 8, "metadata array nesting exceeds 8");
        Ok(match ty {
            0 => self.bytes::<1>()?[0].into(),
            1 => i8::from_le_bytes(self.bytes()?).into(),
            2 => u16::from_le_bytes(self.bytes()?).into(),
            3 => i16::from_le_bytes(self.bytes()?).into(),
            4 => self.u32()?.into(),
            5 => i32::from_le_bytes(self.bytes()?).into(),
            6 => f32::from_le_bytes(self.bytes()?).into(),
            7 => {
                let b = self.bytes::<1>()?[0];
                ensure!(b <= 1, "invalid boolean");
                (b == 1).into()
            }
            8 => self.string(MAX_STR)?.into(),
            9 => {
                let child = self.u32()?;
                let n = self.u64()?;
                ensure!(
                    child <= 12
                        && n <= self.input.limit()
                            / match child {
                                2 | 3 => 2,
                                4..=6 => 4,
                                8 | 10..=12 => 8,
                                9 => 12,
                                _ => 1,
                            },
                    "invalid metadata array type {child} or length {n}"
                );
                self.remaining = self
                    .remaining
                    .checked_sub(n)
                    .context("metadata item budget exceeded")?;
                let mut values = Vec::with_capacity(n.min(4096) as usize);
                for _ in 0..n {
                    values.push(self.value(child, depth + 1)?);
                }
                Value::Array(values)
            }
            10 => self.u64()?.into(),
            11 => i64::from_le_bytes(self.bytes()?).into(),
            12 => f64::from_le_bytes(self.bytes()?).into(),
            _ => bail!("unknown metadata value type {ty}"),
        })
    }
}

pub fn read(
    input: impl Read,
    length: u64,
    check_metadata: impl FnOnce(&Metadata) -> Result<()>,
) -> Result<Directory> {
    let mut budget = MAX_ITEMS;
    read_budgeted(input, length, &mut budget, check_metadata)
}

pub(crate) fn read_budgeted(
    input: impl Read,
    length: u64,
    budget: &mut u64,
    check_metadata: impl FnOnce(&Metadata) -> Result<()>,
) -> Result<Directory> {
    let cap = length.min(MAX_HEADER);
    let mut r = Reader {
        input: input.take(cap),
        remaining: *budget,
    };
    ensure!(r.bytes::<4>()? == *b"GGUF", "bad GGUF magic");
    let version = r.u32()?;
    ensure!(
        matches!(version, 2 | 3),
        "expected little-endian GGUF v2 or v3, got version {version}"
    );
    let nt = r.u64()?;
    let nk = r.u64()?;
    ensure!(
        nt <= MAX_TENSORS && nk <= 65535,
        "excessive tensor or metadata count ({nt}, {nk})"
    );
    r.remaining = r
        .remaining
        .checked_sub(nk + nt)
        .context("directory item budget exceeded")?;
    let mut meta = Metadata::new();
    for _ in 0..nk {
        let key = r.string(65535)?;
        ensure!(
            !key.is_empty() && !key.contains(char::is_control) && !meta.contains_key(&key),
            "invalid or duplicate metadata key {key:?}"
        );
        let ty = r.u32()?;
        let value = r.value(ty, 0).with_context(|| format!("metadata {key}"))?;
        meta.insert(key, value);
    }
    // A caller can reject an unsupported source before decoding tensor types.
    *budget = r.remaining;
    check_metadata(&meta)?;
    let align = match meta.get("general.alignment") {
        Some(v) => v.as_u64().context("invalid general.alignment")?,
        None => 32,
    };
    ensure!(
        (8..=u32::MAX as u64).contains(&align) && align.is_multiple_of(8),
        "invalid GGUF alignment {align}"
    );
    let mut entries = Vec::with_capacity(nt.min(4096) as usize);
    let mut seen = BTreeSet::new();
    for _ in 0..nt {
        let name = r.string(64)?;
        ensure!(
            !name.is_empty() && !name.contains(char::is_control) && seen.insert(name.clone()),
            "invalid or duplicate tensor {name:?}"
        );
        let rank = r.u32()?;
        ensure!((1..=4).contains(&rank), "{name}: invalid rank {rank}");
        let mut dims = (0..rank).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
        // Accept trailing rank padding without changing contiguous axes.
        while dims.len() > 1 && dims.last() == Some(&1) {
            dims.pop();
        }
        let encoding = encoding(r.u32()?).with_context(|| name.clone())?;
        let bytes = encoding.bytes(&dims).with_context(|| name.clone())?;
        let offset = r.u64()?;
        ensure!(
            offset.is_multiple_of(align),
            "{name}: offset {offset} violates alignment {align}"
        );
        entries.push(Entry {
            name,
            encoding,
            dims,
            offset,
            bytes,
        });
    }
    let start = (cap - r.input.limit()).next_multiple_of(align);
    let mut end = start;
    entries.sort_by_key(|t| t.offset);
    for t in &mut entries {
        t.offset = t
            .offset
            .checked_add(start)
            .context("tensor offset overflow")?;
        ensure!(t.offset >= end, "{} overlaps preceding tensor", t.name);
        end = t
            .offset
            .checked_add(t.bytes)
            .context("tensor range overflow")?;
        ensure!(
            end <= length,
            "{} ends at {end}, beyond file length {length}",
            t.name
        );
    }
    Ok(Directory {
        version,
        data_start: start,
        file_bytes: length,
        meta,
        entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn put_str(bytes: &mut Vec<u8>, s: &str) {
        bytes.extend((s.len() as u64).to_le_bytes());
        bytes.extend(s.as_bytes());
    }
    fn header(n: u64, m: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(n.to_le_bytes());
        b.extend(m.to_le_bytes());
        b
    }
    fn entry(b: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, offset: u64) {
        put_str(b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(offset.to_le_bytes());
    }
    fn issue(data: &[u8], len: u64, reason: &str) {
        let e = read(data, len, |_| Ok(())).unwrap_err();
        assert!(format!("{e:#}").contains(reason), "{e:#}");
    }
    #[test]
    fn reads_mixed_directory_without_payload_and_sorts_by_offset() {
        let mut b = header(2, 2);
        put_str(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(24u32.to_le_bytes());
        put_str(&mut b, "labels");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        put_str(&mut b, "a");
        put_str(&mut b, "b");
        entry(&mut b, "expert", &[256, 2], 23, 48);
        entry(&mut b, "dense", &[12], 0, 0);
        let start = (b.len() as u64).next_multiple_of(24);
        let mut cursor = Cursor::new(&b);
        let directory = read(&mut cursor, start + 48 + 272, |_| Ok(())).unwrap();
        assert_eq!(cursor.position(), b.len() as u64);
        assert_eq!(directory.data_start, start);
        assert_eq!(directory.file_bytes, start + 48 + 272);
        assert_eq!(directory.meta["labels"], serde_json::json!(["a", "b"]));
        assert_eq!(directory.entries[0].encoding, Encoding::F32);
        assert_eq!(directory.entries[1].offset, start + 48);
        assert_eq!(directory.entries[1].bytes, 272);
        issue(&b, start + 48 + 271, "beyond file");
    }
    #[test]
    fn every_matrix_encoding_has_one_gguf_type_and_exact_row_extent() {
        use spud_format::capabilities::MATRIX_ENCODINGS;
        let known: Vec<_> = (0..=255)
            .filter_map(|id| encoding(id).ok().map(|enc| (id, enc)))
            .collect();
        assert_eq!(known.len(), 29);
        for enc in MATRIX_ENCODINGS {
            let matches: Vec<_> = known.iter().filter(|(_, e)| *e == enc).collect();
            assert_eq!(matches.len(), 1, "{enc:?}");
            let (id, _) = *matches[0];
            let (width, size) = enc.block();
            for version in [2u32, 3] {
                let mut raw = header(1, 0);
                raw[4..8].copy_from_slice(&version.to_le_bytes());
                entry(&mut raw, "weight", &[width as u64, 3, 1, 1], id, 0);
                let len = (raw.len() as u64).next_multiple_of(32) + 3 * size as u64;
                let t = read(&raw[..], len, |_| Ok(())).unwrap().entries.remove(0);
                assert_eq!((t.encoding, t.bytes), (enc, 3 * size as u64));
                issue(&raw, len - 1, "beyond file");
            }
        }
    }

    #[test]
    fn low_bit_directories_have_exact_spans_in_both_versions() {
        for version in [2u32, 3] {
            for (id, width, size, enc) in [
                (13, 256, 176, Encoding::Q5_K),
                (14, 256, 210, Encoding::Q6_K),
                (15, 256, 292, Encoding::Q8_K),
                (34, 256, 54, Encoding::TQ1_0),
                (35, 256, 66, Encoding::TQ2_0),
                (40, 64, 36, Encoding::NVFP4),
                (41, 128, 18, Encoding::Q1_0),
                (42, 64, 18, Encoding::Q2_0),
            ] {
                let mut b = header(1, 0);
                b[4..8].copy_from_slice(&version.to_le_bytes());
                entry(&mut b, "weight", &[width, 3, 1, 1], id, 0);
                let len = (b.len() as u64).next_multiple_of(32) + 3 * size;
                let t = read(&b[..], len, |_| Ok(())).unwrap().entries.remove(0);
                assert_eq!(t.dims, [width, 3]);
                assert_eq!((t.encoding, t.bytes), (enc, 3 * size));
                issue(&b, len - 1, "beyond file");
            }
        }
    }
    #[test]
    fn rejects_bad_ranges_dimensions_and_types() {
        for (dims, ty, offset, reason) in [
            (vec![32], 8, 2, "alignment"),
            (vec![0], 0, 0, "shape"),
            (vec![], 0, 0, "rank"),
            (vec![16, 2], 8, 0, "multiple of 32"),
            (vec![1], 777, 0, "unsupported"),
            (vec![u64::MAX], 0, 0, "overflow"),
            (vec![4, u64::MAX], 0, 0, "overflow"),
            (vec![32], 0, u64::MAX - 31, "overflow"),
        ] {
            let mut b = header(1, 0);
            entry(&mut b, "t", &dims, ty, offset);
            issue(&b, u64::MAX, reason);
        }
        for (name, reason) in [("t", "duplicate"), ("u", "overlaps")] {
            let mut b = header(2, 0);
            entry(&mut b, "t", &[32], 8, 0);
            entry(&mut b, name, &[32], 8, 32);
            issue(&b, 1024, reason);
        }
    }
    #[test]
    fn rejects_bad_headers_before_large_allocations() {
        issue(b"bad!", 4, "magic");
        issue(b"GGUF\x01\0\0\0", 8, "version");
        issue(&header(u64::MAX, 0), 24, "count");
        issue(&header(1, 0), 24, "truncated");
        let mut b = header(0, 1);
        put_str(&mut b, "evil");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        issue(&b, u64::MAX, "array");
        let mut b = header(0, 2);
        for _ in 0..2 {
            put_str(&mut b, "duplicate");
            b.extend(7u32.to_le_bytes());
            b.push(0);
        }
        issue(&b, 200, "duplicate");
    }
}
