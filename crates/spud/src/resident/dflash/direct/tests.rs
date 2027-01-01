use super::*;
#[test]
fn global_layer_retains_every_position_and_skips_rotary() {
    let g = Geometry {
        width: 3072,
        ff: 12288,
        layers: 5,
        vocab: 262144,
        heads: 24,
        kv: 8,
        theta: 10000.,
        eps: 1e-6,
        causal: false,
        candidates: 32,
        block: 16,
        conv: 4,
        window: 4096,
        global: Some(16384),
    };
    assert_eq!(g.rings(), (4 * 4096 + 16384) * 2 * 1024 * 4);
    assert_eq!(g.capture_rows(8192), 8192);
    assert!(g.rope(3).mode == PositionEncoding::NeoX);
    assert!(g.rope(4).mode == PositionEncoding::NoPe);
    let local = Geometry { global: None, ..g };
    assert_eq!(local.capture_rows(8192), 4096);
    assert_eq!(local.rings(), 5 * 4096 * 2 * 1024 * 4);
    assert!(local.rope(4).mode == PositionEncoding::NeoX);
}

#[test]
fn q8_draft_blocks_are_decodable() -> Result<()> {
    let mut input = [0u8; 128];
    for (i, b) in input[..64].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let x = if i % 2 == 0 { 127f32 } else { -127f32 };
        *b = half::bf16::from_f32(x).to_le_bytes();
    }
    let mut out = [42u8; 68];
    pack_q8(&input, &mut out)?;
    let mut actual = [0f32; 32];
    spud_reference::quant::block(Encoding::Q8_0, &out[..34], &mut actual)?;
    assert!(
        actual
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&x| x == [127., -127.])
    );
    assert!(out[34..].iter().all(|&v| v == 0));
    assert!(pack_q8(&input[1..], &mut out).is_err());
    assert!(pack_q8(&input, &mut out[..34]).is_err());
    input[..2].copy_from_slice(&half::bf16::NAN.to_le_bytes());
    assert!(pack_q8(&input, &mut out).is_err());
    Ok(())
}
#[test]
fn confidence_keeps_only_a_reliable_prefix() {
    assert_eq!(confident_prefix(&[0.5f32.to_bits()]), 0);
    assert_eq!(confident_prefix(&[3f32.to_bits()]), 1);
    for (gaps, n) in [
        ([2., 3.], 2),
        ([1.5, 9.], 1),
        ([1.49, 9.], 0),
        ([9., 0.], 1),
        ([f32::NAN, 2.], 0),
        ([3., f32::INFINITY], 1),
    ] {
        assert_eq!(confident_prefix(&gaps.map(f32::to_bits)), n);
    }
}
#[test]
fn shortlist_follows_confirmed_ids() {
    use crate::resident::dflash::{PREFIX, compact_vocab, observe_id};
    let mut misses = 0;
    for id in [PREFIX, PREFIX - 1, PREFIX, 1] {
        observe_id(&mut misses, id as u32);
    }
    assert!(compact_vocab(misses));
    observe_id(&mut misses, PREFIX as u32);
    assert!(!compact_vocab(misses));
    for _ in 0..12 {
        observe_id(&mut misses, 42);
    }
    assert!(compact_vocab(misses));
}

#[test]
#[ignore = "requires gfx1201"]
fn device_draft_partial_matches_serial_attention() -> Result<()> {
    let mut gpu = Gpu::open_dense()?;
    let mut make = |n: usize, shift: usize| -> Result<Span> {
        let s = gpu.alloc(n * 4)?;
        let v: Vec<_> = (0..n)
            .map(|i| (((i * 37 + shift) % 269) as f32 - 134.) / 97.)
            .collect();
        s.upload(&v)?;
        Ok(s)
    };
    let q = make(16 * 32 * 128, 11)?;
    let k = make(16 * 1024, 7)?;
    let v = make(16 * 1024, 13)?;
    let ring = make(4300 * 2048, 333)?;
    let scratch = gpu.alloc(132 * 16 * 32 * 32 * 4)?;
    let serial = gpu.alloc(q.size())?;
    let split = gpu.alloc(q.size())?;
    for (heads, pos, history) in [
        (32usize, 0u32, 2048u32),
        (32, 256, 2048),
        (32, 2044, 2048),
        (24, 4103, 4096),
        (24, 4300, 0),
    ] {
        let slices = (pos + 16).div_ceil(128).min(32);
        launch!(
            gpu,
            c"aux_attention",
            heads * 16,
            32,
            q,
            k,
            v,
            serial,
            ring,
            pos,
            16u32,
            128u32,
            0u32,
            history
        );
        launch!(
            gpu,
            c"draft_partial",
            heads * slices as usize,
            128,
            q,
            k,
            v,
            ring,
            scratch,
            pos,
            heads as u32,
            history,
            slices
        );
        launch!(gpu, c"draft_merge", heads * 16, 32, scratch, split, slices);
        let mut a = vec![0f32; heads * 16 * 128];
        let mut b = a.clone();
        serial.read(&mut a)?;
        split.read(&mut b)?;
        for (i, (x, y)) in a.into_iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() < 0.0001,
                "heads={heads} pos={pos} history={history} i={i} {x} != {y}"
            );
        }
    }
    Ok(())
}
