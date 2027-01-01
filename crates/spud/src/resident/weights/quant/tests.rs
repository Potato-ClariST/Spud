use super::*;
use crate::resident::operators::hc;
use spud_reference::{Gemv, Scalar};

#[test]
fn shortlist_ranges() {
    for (list, count) in [
        (Shortlist::Ordinary, 49472),
        (Shortlist::Hk, 49472),
        (Shortlist::Hybrid, 106904),
    ] {
        let mut end = 0;
        let mut rows = 0;
        for (start, len) in list.ranges() {
            assert!(start >= end && start.is_multiple_of(4) && len.is_multiple_of(4));
            end = start + len;
            rows += len;
        }
        assert_eq!((end, rows), (248320, count));
        for id in 0..=248320 {
            let included = match list {
                Shortlist::Ordinary => matches!(id, 0..49152 | 151640..151680 | 248040..248320),
                Shortlist::Hk => {
                    matches!(id, 0..16384 | 94208..126976 | 151640..151680 | 248040..248320)
                }
                Shortlist::Hybrid => matches!(id, 0..49152 | 94208..151680 | 248040..248320),
            };
            assert_eq!(list.contains(id), included, "{list:?} token {id}");
        }
    }
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_shortlist_ids() -> Result<()> {
    let mut g = Gpu::open()?;
    let logits = g.alloc(106904 * 4)?;
    let dst = g.alloc(4)?;
    for (list, boundaries) in [
        (
            Shortlist::Ordinary,
            &[
                (0, 0),
                (49151, 49151),
                (49152, 151640),
                (49191, 151679),
                (49192, 248040),
                (49471, 248319),
            ][..],
        ),
        (
            Shortlist::Hk,
            &[
                (0, 0),
                (16383, 16383),
                (16384, 94208),
                (49151, 126975),
                (49152, 151640),
                (49191, 151679),
                (49192, 248040),
                (49471, 248319),
            ][..],
        ),
        (
            Shortlist::Hybrid,
            &[
                (0, 0),
                (49151, 49151),
                (49152, 94208),
                (106623, 151679),
                (106624, 248040),
                (106903, 248319),
            ][..],
        ),
    ] {
        logits.clear()?;
        let check = |expected| -> Result<()> {
            shortlist_argmax(&g, logits, dst, list)?;
            let mut got = [0u32];
            dst.read(&mut got)?;
            assert_eq!(got[0], expected, "{list:?}");
            Ok(())
        };
        for &(compact, token) in boundaries {
            let peak = logits.floats(compact, 1);
            peak.upload(&[1f32])?;
            check(token)?;
            peak.clear()?;
        }
        // Tie across each cut, then make the second candidate invalid.
        for &[(lo, token), (hi, _)] in boundaries[1..].as_chunks::<2>().0 {
            assert_eq!(hi, lo + 1);
            let scores = logits.floats(lo, 2);
            scores.upload(&[1f32, 1.])?;
            check(token)?;
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                scores.upload(&[1f32, invalid])?;
                check(u32::MAX)?;
            }
            scores.clear()?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_hc_packed_operands() -> Result<()> {
    let mut g = Gpu::open()?;
    let q = g.alloc(1 << 20)?;
    g.quant = Some(q);
    let x = g.alloc(8192 * 4)?;
    let gain = g.alloc(x.size())?;
    let norm = g.alloc(x.size())?;
    let input = g.alloc(2048 * 4)?;
    let blocks = g.alloc(64 * 36)?;
    let code = g.alloc(260 * 4)?;
    // Vary the reduction inputs over twenty binary orders of magnitude.
    // Constant loop bounds can change the compiler's FP contraction order.
    let mut seed = 911u32;
    for sample in 0..=128 {
        let scale = 2f32.powi(sample % 21 - 10);
        let data = (0..8192)
            .map(|i| {
                if sample == 0 {
                    return ((i * 107 % 1777) as f32 - 888.) / 317.;
                }
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                scale * (seed as i32 as f32 / 2147483648.0)
            })
            .collect::<Vec<_>>();
        x.upload(&data)?;
        gain.upload(&data.iter().rev().copied().collect::<Vec<_>>())?;
        let bytes = |buf: Span, n| -> Result<Vec<u8>> {
            let mut result = vec![0u8; n];
            buf.read(&mut result)?;
            Ok(result)
        };
        crate::resident::operators::norm::fp32(&g, x, gain, norm, 4, [2048; 3])?;
        pack_reference(&g, norm, (8192, 8192), 1, 0, Q8_0, None)?;
        let packed = bytes(q, 256 * 36)?;
        // The normalized rows and the scales must give the same input.
        let gates = gain;
        let read = |streams| -> Result<Vec<u8>> {
            input.clear()?;
            blocks.clear()?;
            hc::read(&g, streams, gates, input, Some(blocks), 1)?;
            let mut result = bytes(input, 2048 * 4)?;
            result.extend(bytes(blocks, 64 * 36)?);
            Ok(result)
        };
        let expected = read(hc::Normed::Rows(norm))?;
        assert!(expected.iter().any(|&b| b != 0));
        norm.clear()?;
        q.clear()?;
        super::hc::norm_pack(&g, (x, gain, norm.floats(0, 4)), None, q, 0, 1)?;
        assert!(bytes(q, 256 * 36)? == packed, "sample {sample}");
        let scaled = hc::Normed::Scaled {
            streams: x,
            gain,
            scales: norm.floats(0, 4),
        };
        assert!(read(scaled)? == expected, "sample {sample}");
        for (write, enc) in [(false, Q8_0), (true, Q8_0), (true, Q6_K)] {
            code.upload(&data[..260])?;
            hc_code(&g, code, write, None, 1)?;
            q.clear()?;
            pack_reference(&g, code, (256, 256), 1, 0, enc, None)?;
            let gates = bytes(code.floats(256, 4), 16)?;
            let packed = bytes(q, 8 * 36)?;
            q.clear()?;
            code.upload(&data[..260])?;
            hc_code(&g, code, write, Some((q, enc)), 1)?;
            assert_eq!(bytes(code.floats(256, 4), 16)?, gates);
            assert_eq!(bytes(q, 8 * 36)?, packed);
        }
    }
    Ok(())
}

mod decode;
mod operands;
mod prompt;
mod prompt16;

#[test]
#[ignore = "requires native gfx1201"]
fn device_hc_inject_pack() -> Result<()> {
    let mut g = Gpu::open()?;
    let x = g.alloc(8192 * 8 * 4)?;
    let gain = g.alloc(8192 * 4)?;
    let values = g.alloc(2048 * 8 * 4)?;
    let scales = g.alloc(8 * 4 * 4)?;
    let code = g.alloc(260 * 8 * 4)?;
    let q = g.alloc(256 * 36 * 8)?;
    let mut seed = 479u32;
    let mut generate = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) / 1234567890.
            })
            .collect::<Vec<_>>()
    };
    gain.upload(&generate(8192))?;
    for n in 1..=8 {
        let input = generate(n * 8192);
        values.upload(&generate(2048 * n))?;
        code.upload(&generate(260 * n))?;
        let run = |fused: bool| -> Result<Vec<u8>> {
            x.upload(&input)?;
            // Nothing may survive from the other path.
            scales.clear()?;
            q.clear()?;
            let inject = fused.then_some((code, values));
            if !fused {
                hc::inject(&g, x, code, values, n)?;
            }
            super::hc::norm_pack(&g, (x, gain, scales), inject, q, 0, n)?;
            let mut bytes = vec![0u8; n * (8192 * 4 + 16 + 256 * 36)];
            let (a, b) = bytes.split_at_mut(n * 8192 * 4);
            x.read(a)?;
            scales.read(&mut b[..n * 16])?;
            q.read(&mut b[n * 16..])?;
            Ok(bytes)
        };
        ensure!(run(false)? == run(true)?, "changed HC injection {n}");
    }
    Ok(())
}
mod universal;
