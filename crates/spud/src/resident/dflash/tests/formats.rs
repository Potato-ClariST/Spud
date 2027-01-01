//! Draft checkpoints of every encoding, without a model.
use super::*;
use crate::resident::operators::tests::formats::{FORMATS, fixture};
use linear::{Pass, Weight, pack_bytes};
use serde_json::json;
use source::{check, place, table};
use spud_format::layout::Encoding::{self, *};
use spud_reference::gguf::Metadata;
use weights::{MASK, check_mask, to_bf16};

type Entries = Vec<(String, Encoding, Vec<u64>, u64, u64)>;

fn entries(matrix: Encoding, small: Encoding) -> Result<Entries> {
    let mut offset = 0;
    table()
        .into_iter()
        .map(|(name, _, dims)| {
            let enc = if dims.len() == 2 { matrix } else { small };
            let bytes = enc.bytes(dims)?;
            let row = (name, enc, dims.to_vec(), offset, bytes);
            offset += bytes;
            Ok(row)
        })
        .collect()
}

#[test]
fn every_encoding_has_an_exact_layout() -> Result<()> {
    assert_eq!(table().len(), 81);
    for enc in FORMATS {
        for small in [F32, F16, BF16] {
            let (slots, bytes) = place(entries(enc, small)?)?;
            assert_eq!(slots.len(), 81);
            let mut end = 0;
            let mut spans: Vec<_> = slots.values().collect();
            spans.sort_by_key(|s| s.start);
            for slot in spans {
                assert!(slot.start >= end && slot.start - end < 64 && slot.start % 64 == 0);
                let matrix = slot.dims.len() == 2;
                assert_eq!(slot.loaded, if matrix { enc } else { BF16 });
                assert_eq!(slot.size as u64, slot.loaded.bytes(slot.dims)?);
                end = slot.start + slot.size;
            }
            assert_eq!(end, bytes);
        }
    }
    let original = place(entries(BF16, BF16)?)?.1;
    assert!(original.abs_diff(PINNED_BYTES) < 81 * 64);
    Ok(())
}

#[test]
fn incompatible_checkpoints_fail_with_the_tensor_name() -> Result<()> {
    let good = entries(Q4_K, F32)?;
    let fails = |change: &dyn Fn(&mut Entries), text: &str| {
        let mut bad = good.clone();
        change(&mut bad);
        let error = place(bad).unwrap_err().to_string();
        assert!(error.contains(text), "{error}");
    };
    fails(&|e| drop(e.pop()), "missing DFlash2 tensor blk.4.");
    fails(
        &|e| e[0].2 = vec![2048, 10240],
        "fc.weight: expected dimensions",
    );
    fails(&|e| e[0].4 -= 1, "fc.weight: invalid encoded length");
    fails(&|e| e[0].4 += 1, "fc.weight: invalid encoded length");
    fails(&|e| e[1].1 = Q8_0, "unsupported encoding Q8_0");
    fails(
        &|e| e[0].1 = TQ1_0,
        if cfg!(feature = "matrix-trial") {
            "invalid encoded length"
        } else {
            "unsupported encoding TQ1_0"
        },
    );
    fails(
        &|e| e.push(("extra.weight".into(), F32, vec![1], 0, 4)),
        "unexpected DFlash2 tensor extra.weight",
    );
    Ok(())
}

#[test]
fn metadata_must_match_the_compiled_graph() {
    let good: Metadata = [
        ("general.architecture", json!("dflash")),
        ("dflash.block_count", json!(5)),
        ("dflash.embedding_length", json!(2048)),
        ("dflash.feed_forward_length", json!(6144)),
        ("dflash.attention.head_count", json!(16)),
        ("dflash.attention.head_count_kv", json!(2)),
        ("dflash.attention.key_length", json!(128)),
        ("dflash.attention.value_length", json!(128)),
        ("dflash.attention.sliding_window", json!(2048)),
        ("dflash.attention.causal", json!(true)),
        ("dflash.attention.layer_norm_rms_epsilon", json!(1e-6f32)),
        ("dflash.rope.freq_base", json!(1e7f32)),
        ("dflash.block_size", json!(8)),
        ("dflash.conv_kernel_size", json!(2)),
        ("dflash.conv_group_size", json!(16)),
        ("dflash.selector_rank", json!(256)),
        ("dflash.selector_top_k", json!(16)),
        ("dflash.target_layers", json!([20, 24, 28, 32, 36])),
        ("tokenizer.ggml.mask_token_id", json!(MASK)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    check(&good).unwrap();
    for (key, value) in [
        ("general.architecture", json!("llama")),
        ("dflash.block_count", json!(6)),
        ("dflash.target_layers", json!([19, 23, 27, 31, 35])),
        ("dflash.rope.freq_base", json!(1e6)),
        ("dflash.attention.causal", json!(false)),
        ("tokenizer.ggml.mask_token_id", json!(248044)),
    ] {
        let mut bad = good.clone();
        bad.insert(key.into(), value);
        let error = check(&bad).unwrap_err().to_string();
        assert!(
            error.contains(key.rsplit('.').next().unwrap())
                || error.contains("mask")
                || error.contains("causal")
        );
    }
    let mut missing = good;
    missing.remove("dflash.block_size");
    assert!(check(&missing).is_err());
}

fn assets() -> Metadata {
    let mut tokens = vec![json!("x"); MASK as usize + 1];
    tokens[MASK as usize] = json!("[PAD248077]");
    [
        ("tokens".to_owned(), json!(tokens)),
        ("token_type".to_owned(), json!(vec![5; MASK as usize + 1])),
        ("padding_token_id".to_owned(), json!(248044)),
    ]
    .into_iter()
    .collect()
}

#[test]
fn mask_rows_of_every_encoding_are_checked_by_value() -> Result<()> {
    let good = assets();
    for enc in FORMATS {
        let (row, _) = fixture(enc, 2048, 1)?;
        check_mask(&good, enc, &row)?;
        assert!(check_mask(&good, enc, &row[1..]).is_err());
        assert!(check_mask(&good, enc, &vec![0; row.len()]).is_err());
    }
    let nan = f32::NAN.to_le_bytes().repeat(2048);
    assert!(check_mask(&good, F32, &nan).is_err());
    assert!(check_mask(&good, TQ1_0, &[0; 432]).is_err());
    let (row, _) = fixture(Q8_0, 2048, 1)?;
    for key in ["tokens", "token_type", "padding_token_id"] {
        let mut missing = good.clone();
        missing.remove(key);
        assert!(check_mask(&missing, Q8_0, &row).is_err(), "{key}");
    }
    let mut short = good.clone();
    short.insert("tokens".into(), json!(["x"]));
    assert!(check_mask(&short, Q8_0, &row).is_err());
    let mut wrong = good;
    wrong.insert("padding_token_id".into(), json!(MASK));
    let (row, _) = fixture(Q5_K, 2048, 1)?;
    assert!(check_mask(&wrong, Q5_K, &row).is_err());
    Ok(())
}

#[test]
fn small_tensors_round_to_bf16() -> Result<()> {
    let one = f32::from_bits;
    for (x, bits) in [
        (1.0, 0x3f80),
        (-2.5, 0xc020),
        (one(0x3f80_8000), 0x3f80),
        (one(0x3f81_8000), 0x3f82),
        (one(0x3f80_8001), 0x3f81),
        (0.0, 0),
    ] {
        assert_eq!(to_bf16(F32, &x.to_le_bytes())?, u16::to_le_bytes(bits));
    }
    assert_eq!(to_bf16(F16, &0x3c00u16.to_le_bytes())?, [0x80, 0x3f]);
    for bits in [0x3f80u16, 0xc020, 0x7f7f, 0x0001] {
        assert_eq!(to_bf16(BF16, &bits.to_le_bytes())?, bits.to_le_bytes());
    }
    for bits in [0x7f80u16, 0xff80, 0x7fc0] {
        assert!(to_bf16(BF16, &bits.to_le_bytes()).is_err());
    }
    for x in [f32::NAN, f32::INFINITY, f32::MAX] {
        assert!(to_bf16(F32, &x.to_le_bytes()).is_err());
    }
    Ok(())
}

fn rows(n: usize, cols: usize) -> Vec<f32> {
    (0..n * cols)
        .map(|i| ((i * 37 + i / cols * 77) % 217) as f32 / 109. - 0.95)
        .collect()
}

// The error of a dot product relative to the norms of its operands.
fn error(w: &[f32], x: &[f32], y: &[f32], cols: usize) -> f64 {
    let norm = |v: &[f32]| v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let count = w.len() / cols;
    let (mut e, mut s) = (0f64, 0f64);
    for (x, y) in x.chunks_exact(cols).zip(y.chunks_exact(count)) {
        let size = norm(x);
        for (w, &y) in w.chunks_exact(cols).zip(y) {
            let dot: f64 = w
                .iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            e += (dot - f64::from(y)).powi(2);
            s += norm(w) * size;
        }
    }
    (e / s).sqrt()
}

#[test]
#[ignore = "requires gfx1201"]
fn device_draft_weights() -> Result<()> {
    const COLS: usize = 2048;
    const ROWS: usize = 256;
    let mut g = Gpu::open()?;
    let x = g.alloc(128 * COLS * 4)?;
    let input = rows(128, COLS);
    x.upload(bytes(&input))?;
    let y = [g.alloc(128 * ROWS * 4)?, g.alloc(128 * ROWS * 4)?];
    let pack = g.alloc(pack_bytes(128, COLS))?;
    let read = |span: Span, n: usize| -> Result<Vec<f32>> {
        let mut out = vec![0f32; n * ROWS];
        span.read(&mut out)?;
        Ok(out)
    };
    for enc in FORMATS {
        let (raw, values) = fixture(enc, COLS, ROWS)?;
        let data = g.alloc(raw.len())?;
        data.upload(&raw)?;
        let weight = || Weight::new("test.weight", data, enc, &[COLS as u64, ROWS as u64]);
        let (a, b) = (weight()?, weight()?);
        let mut worst = 0f64;
        for n in [1, 2, 3, 5, 8, 9, 40, 128] {
            let pass = Pass {
                g: &g,
                opt: graph::Options::ALL,
                n,
                pack,
            };
            a.project(&pass, x, y[0])?;
            let single = read(y[0], n)?;
            let e = error(&values, &input[..n * COLS], &single, COLS);
            ensure!(e < 1e-3, "{enc:?} rows={n}: error {e}");
            worst = worst.max(e);
            a.pair(&b, &pass, x, y)?;
            for span in y {
                let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                ensure!(bits(read(span, n)?) == bits(single.clone()), "{enc:?} pair");
            }
        }
        eprintln!("draft {enc:?} error {worst:.2e}");
    }
    Ok(())
}

fn bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and the byte slice keeps the borrow.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

#[test]
#[ignore = "requires gfx1201"]
fn device_draft_selector() -> Result<()> {
    const TOKENS: usize = 2048;
    let mut g = Gpu::open()?;
    let partial = g.alloc(7 * 128 * 16 * 8)?;
    let hidden = g.alloc(7 * 256 * 4)?;
    let ids = g.alloc(7 * 4)?;
    let h = rows(7, 256);
    hidden.upload(bytes(&h))?;
    // Sixteen finite candidates per position, one in every eighth list.
    let candidate = |p: usize, i: usize| ((p * 331 + i * 97 + 5) % TOKENS, 4. - i as f32 * 0.25);
    let mut lists = vec![0u8; 7 * 128 * 16 * 8];
    for (j, slot) in lists.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (p, list, rank) = (j / 2048, j / 16 % 128, j % 16);
        let (id, score) = if list % 8 == 0 && rank == 0 {
            let (id, score) = candidate(p, list / 8);
            (id as u32, score)
        } else {
            (u32::MAX - j as u32, f32::NEG_INFINITY)
        };
        slot[..4].copy_from_slice(&id.to_le_bytes());
        slot[4..].copy_from_slice(&score.to_le_bytes());
    }
    partial.upload(&lists)?;
    for (i, enc) in FORMATS.into_iter().enumerate() {
        let other = FORMATS[(i + 7) % FORMATS.len()];
        let mut tables = Vec::new();
        for enc in [enc, other] {
            let (raw, values) = fixture(enc, 256, TOKENS)?;
            let data = g.alloc(raw.len())?;
            data.upload(&raw)?;
            tables.push((
                Weight::new("codes", data, enc, &[256, TOKENS as u64])?,
                values,
            ));
        }
        let [(pred, p), (succ, s)] = <[_; 2]>::try_from(tables).ok().unwrap();
        graph::select(&g, [&pred, &succ], partial, hidden, ids, 9, 7)?;
        let mut got = [0u32; 7];
        ids.read(&mut got)?;
        let mut previous = 9;
        for (row, &id) in got.iter().enumerate() {
            let score = |c: usize| -> (usize, f64) {
                let (token, base) = candidate(row, c);
                let sum: f64 = (0..256)
                    .map(|k| {
                        f64::from(p[previous * 256 + k])
                            * f64::from(h[row * 256 + k])
                            * f64::from(s[token * 256 + k])
                    })
                    .sum();
                (token, f64::from(base) + sum)
            };
            let best = (0..16)
                .map(score)
                .fold((0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
            ensure!(
                id as usize == best.0,
                "{enc:?}/{other:?} row {row}: {id} {best:?}"
            );
            previous = best.0;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201"]
fn device_draft_embedding() -> Result<()> {
    // Both rows of a table with the target's 248,320 tokens.
    let mut g = Gpu::open()?;
    let out = g.alloc(2 * 2048 * 4)?;
    let table = g.alloc(8192 * (MASK as usize + 1))?;
    for enc in FORMATS {
        let (raw, values) = fixture(enc, 2048, 2)?;
        let row = raw.len() / 2;
        table.part(3 * row, row).upload(&raw[..row])?;
        table.part(MASK as usize * row, row).upload(&raw[row..])?;
        graph::embed(&g, table, enc, out, 3, 2)?;
        let mut got = vec![0f32; 4096];
        out.read(&mut got)?;
        let e = crate::relative(&values, &got);
        ensure!(e < 1e-6, "{enc:?} embedding error {e}");
    }
    Ok(())
}
