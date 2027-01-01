use super::*;
use crate::layout::Encoding::{self, *};
use std::io::Cursor;
fn tensor(enc: Encoding, dims: Vec<u64>, ple: bool) -> Tensor {
    let layout = Layout::for_tensor(enc, ple);
    Tensor {
        name: if ple { crate::graph::TABLE } else { "test" }.into(),
        role: if ple { Role::Ple } else { Role::Decoder },
        encoding: enc,
        layout,
        source: 0,
        offset: 0,
        stored_bytes: layout.stored_bytes(enc, &dims).unwrap(),
        sha256: String::new(),
        dims,
    }
}
fn data(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| (i.wrapping_mul(131) ^ (i >> 5)) as u8)
        .collect()
}

#[test]
fn no_external_resources_skip_the_opener() -> Result<()> {
    let files = open_required::<Cursor<Vec<u8>>>(Path::new("model.spud"), &[], |_| {
        panic!("a resource-free list must not probe the filesystem")
    })?;
    assert!(files.is_empty());
    Ok(())
}

#[test]
fn v1_ple_resource_is_unique_and_mandatory() -> Result<()> {
    assert!(RequiredFile::ple(&[]).is_err());
    let mut tensors = [
        tensor(Q8_0, vec![128, 2], true),
        tensor(Q8_0, vec![128, 2], true),
    ];
    assert!(RequiredFile::ple(&tensors).is_err());
    let table = &mut tensors[..1];
    table[0].offset = PAGE as u64;
    assert!(RequiredFile::ple(table).is_err());
    table[0].offset = 0;
    table[0].layout = Layout::DenseLe;
    assert!(RequiredFile::ple(table).is_err());
    table[0].layout = Layout::Ple4096;
    table[0].name = "../other".into();
    assert!(RequiredFile::ple(table).is_err());
    Ok(())
}

#[test]
fn required_files_use_format_paths_and_exact_physical_lengths() -> Result<()> {
    // 31 Q8_0 rows use two whole pages. A logical byte count would accept
    // a truncated second page.
    let table = [tensor(Q8_0, vec![128, 31], true)];
    let required = [RequiredFile::ple(&table)?];
    let path = Path::new("models/測試.v1.spud");
    let mut calls = 0;
    let files = open_required(path, &required, |p| {
        calls += 1;
        assert_eq!(p, Path::new("models/測試.v1.spudple"));
        Ok(Cursor::new(vec![1u8; PAGE * 2]))
    })?;
    assert_eq!(calls, 1);
    assert_eq!(files[&Role::Ple].position(), 0);
    for length in [0, 31 * 136, 2 * PAGE - 1, 2 * PAGE + 1] {
        let err =
            open_required(path, &required, |_| Ok(Cursor::new(vec![0u8; length]))).unwrap_err();
        assert!(err.to_string().contains("wrong .spudple length"));
    }
    let err =
        open_required::<Cursor<Vec<u8>>>(path, &required, |_| Err(io::ErrorKind::NotFound.into()))
            .unwrap_err();
    assert!(err.to_string().contains("opening .spudple"));
    Ok(())
}

#[test]
fn malformed_pack_fails_before_opening_companions() {
    for verify in [false, true] {
        let mut main = Cursor::new([0u8; 64]);
        let err = read_with_resources::<Cursor<Vec<u8>>>(
            &mut main,
            Path::new("bad.spud"),
            verify,
            |_| panic!("opening unvalidated resources"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid Spud pack magic"));
    }
}

fn check(t: &mut Tensor, original: &[u8]) -> Vec<u8> {
    let mut packed = Vec::new();
    let hash = encode(t, &mut Cursor::new(original), &mut packed).unwrap();
    assert_eq!(packed.len() as u64, t.stored_bytes);
    let mut bytes = Vec::new();
    let (digest, page_hash) = transform(t, &mut packed.as_slice(), &mut bytes, true).unwrap();
    assert_eq!(page_hash, hash);
    assert_eq!(digest, t.sha256);
    assert_eq!(bytes, original);
    packed
}
#[test]
fn every_encoding_round_trips_across_partial_tiles() {
    for enc in [
        F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_K, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS,
        IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4, NVFP4, Q1_0, Q2_0,
        TQ1_0, TQ2_0,
    ] {
        let (values, bytes) = enc.block();
        let mut t = tensor(enc, vec![values as u64, 37], false);
        let original = data(37 * bytes);
        let packed = check(&mut t, &original);
        assert_eq!(
            t.layout,
            if values == 1 {
                Layout::DenseLe
            } else {
                Layout::BlockLe
            }
        );
        assert_eq!(packed, original);
    }
}
#[test]
fn q8_reference_values_survive_batch_boundaries() {
    // Independent constructed Q8_0 blocks. FP16 0x3800 is exactly 1/2.
    let blocks = 65539;
    let mut t = tensor(Q8_0, vec![32, blocks], false);
    let mut original = Vec::new();
    for i in 0..blocks {
        original.extend([0, 0x38]);
        for j in 0..32 {
            original.push((j as i8 - 16 + i as i8 % 8) as u8);
        }
    }
    let packed = check(&mut t, &original);
    for i in [0, 1, 31, 32, 61680, 61681, 65538] {
        let byte = |j: usize| packed[i * 34 + j];
        assert_eq!([byte(0), byte(1)], [0, 0x38]);
        let mut dot = 0.0;
        for j in 0..32 {
            dot += 0.5 * (byte(j + 2) as i8 as f32);
        }
        assert_eq!(dot, -8.0 + 16.0 * (i as i8 % 8) as f32);
    }
}
#[test]
fn verification_recycles_buffers_and_checks_each_tensor() -> Result<()> {
    let mut pack = vec![0u8; PAGE];
    let mut tensors = vec![];
    for rows in [100003, 1, 37] {
        let mut t = tensor(Q8_0, vec![32, rows], false);
        t.offset = pack.len() as u64;
        pack.extend(check(&mut t, &data(rows as usize * 34)));
        pack.resize(pack.len().next_multiple_of(PAGE), 0);
        tensors.push(t);
    }
    let mut table = tensor(Q8_0, vec![128, 25231], true);
    let mut ple = check(&mut table, &data(25231 * 136));
    tensors.push(table);
    let hash = hex::encode(Sha256::digest(&ple));
    let verify = |main: &[u8], side: &[u8], expected: &str| {
        verify_payloads(
            &mut Cursor::new(main),
            &mut Cursor::new(side),
            &tensors,
            expected,
        )
    };
    verify(&pack, &ple, &hash)?;
    for pos in [
        PAGE + 2 * 1024 * 1024,
        tensors[1].offset as usize,
        pack.len() - 1,
    ] {
        pack[pos] ^= 1;
        assert!(verify(&pack, &ple, &hash).is_err());
        pack[pos] ^= 1;
    }
    // A matching physical hash alone cannot hide changed logical data
    // or nonzero padding in a final partial page.
    for pos in [2 * 1024 * 1024, ple.len() - 1] {
        ple[pos] ^= 1;
        let altered = hex::encode(Sha256::digest(&ple));
        assert!(verify(&pack, &ple, &altered).is_err());
        ple[pos] ^= 1;
    }
    assert!(verify(&pack[..PAGE + 5], &ple, &hash).is_err());
    Ok(())
}

#[test]
fn cancellation_stops_at_next_chunk() {
    let cancelled = std::sync::atomic::AtomicBool::new(true);
    let mut source = Cursor::new(vec![0u8; PAGE * 3]);
    let mut t = tensor(Q8_0, vec![32, 1], false);
    t.offset = PAGE as u64;
    let error = checks::main_file(&mut source, &[t], &cancelled).unwrap_err();
    assert!(error.is::<checks::Cancelled>());
    assert!(source.position() <= PAGE as u64);
}

#[test]
fn parallel_verification_checks_both_files() -> Result<()> {
    let mut main = tensor(Q8_0, vec![32, 4], false);
    main.offset = PAGE as u64;
    let mut table = tensor(Q8_0, vec![128, 2], true);
    let mut pack = vec![0; PAGE];
    pack.extend(check(&mut main, &data(136)));
    pack.resize(2 * PAGE, 0);
    let mut ple = check(&mut table, &data(272));
    let pages = hex::encode(Sha256::digest(&ple));
    let tensors = [main, table];
    let verify = |a: &[u8], b: &[u8], hash: &str| {
        verify_payloads(&mut Cursor::new(a), &mut Cursor::new(b), &tensors, hash)
    };
    verify(&pack, &ple, &pages)?;
    assert!(verify(&pack, &ple, "wrong").is_err());
    assert!(verify(&pack, &ple[..PAGE - 1], &pages).is_err());
    pack[PAGE] ^= 1;
    assert!(verify(&pack, &ple, &pages).is_err());
    pack[PAGE] ^= 1;
    ple[0] ^= 1;
    assert!(verify(&pack, &ple, &pages).is_err());
    Ok(())
}

#[test]
fn ple_uses_complete_rows_and_authenticated_zero_padding() {
    for (enc, row, per_page) in [(Q8_0, 136, 30), (IQ4_NL, 72, 56)] {
        let rows = per_page * 512 + 1;
        let mut t = tensor(enc, vec![128, rows as u64], true);
        let original = data(rows * row);
        let mut packed = check(&mut t, &original);
        assert_eq!(packed.len(), 513 * PAGE);
        assert_eq!(
            &packed[PAGE..PAGE + row],
            &original[per_page * row..(per_page + 1) * row]
        );
        packed[PAGE - 1] = 1;
        assert!(transform(&t, &mut packed.as_slice(), &mut std::io::sink(), true).is_err());
    }
}
