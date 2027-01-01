use super::attention::{attend, select_decode, select_rows, select_whole, selected, store_q8};
use super::moe::group_routes;
use super::operators::pages::RADIX_ROWS;
use super::*;
use crate::relative;
use spud_format::layout::Encoding;
use spud_reference::{quant, roundtrip_q8};

#[test]
#[ignore = "requires native gfx1201"]
fn device_wmma_lane_layout() -> Result<()> {
    let mut gpu = Gpu::open()?;
    let a = gpu.alloc(1024)?;
    let b = gpu.alloc(1024)?;
    let c = gpu.alloc(1024)?;
    let out = gpu.alloc(1024)?;
    // Small integers make every multiply and add exact. The two identity
    // products distinguish transposition from an accumulator permutation.
    let matrix: [f32; 256] = std::array::from_fn(|i| i as f32 - 123.);
    let right: [f32; 256] = std::array::from_fn(|i| (i * 11 % 23) as f32 - 11.);
    let identity: [f32; 256] = std::array::from_fn(|i| f32::from(i % 17 == 0));
    let bias: [f32; 256] = std::array::from_fn(|i| (255 - i) as f32);
    c.upload(&bias)?;
    for (x, y) in [
        (&matrix, &identity),
        (&identity, &matrix),
        (&matrix, &right),
    ] {
        a.upload(x)?;
        b.upload(y)?;
        for n in [1usize, 7, 8, 9, 15, 16] {
            launch!(gpu, c"probe_wmma12", 1, 32, a, b, c, out, n as u32);
            let mut got = [0f32; 256];
            out.read(&mut got)?;
            for row in 0..16 {
                for col in 0..16 {
                    let lane = col + 16 * (row / 8);
                    let mut expected = bias[row * 16 + col];
                    if row < n && col < n {
                        for k in 0..n {
                            expected += x[row * 16 + k] * y[k * 16 + col];
                        }
                    }
                    assert_eq!(
                        got[lane * 8 + row % 8],
                        expected,
                        "n={n} row={row} col={col}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_greedy_argmax() -> Result<()> {
    let mut gpu = Gpu::open()?;
    let n = VOCAB as usize;
    let logits = gpu.alloc(n * 4)?;
    let dst = gpu.alloc(4)?;
    let mut row = vec![f32::MIN; n];
    let check = |row: &[f32]| -> Result<()> {
        logits.upload(row)?;
        assert_eq!(device_best(&gpu, logits, dst)?, crate::best(row));
        Ok(())
    };
    check(&row)?;
    row[n - 1] = -0.;
    check(&row)?;
    row[3] = -0.;
    row[4097] = 0.;
    check(&row)?;
    row[n - 2] = f32::MAX;
    row[3985] = f32::MAX;
    check(&row)?;
    for (i, bad) in [
        (0, f32::NEG_INFINITY),
        (n - 1, f32::NAN),
        (22567, f32::INFINITY),
    ] {
        row[i] = bad;
        logits.upload(&row)?;
        assert_eq!(
            device_best(&gpu, logits, dst).unwrap_err().to_string(),
            "nonfinite logits"
        );
        row[i] = 0.;
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_window_argmax() -> Result<()> {
    let mut gpu = Gpu::open()?;
    let n = VOCAB as usize;
    let logits = gpu.alloc(8 * n * 4)?;
    let dst = gpu.alloc(8 * 260 * 4)?;
    let mut data = vec![f32::MIN; 8 * n];
    let mut expected = [0u32; 8];
    for (i, row) in data.chunks_exact_mut(n).enumerate() {
        match i {
            0 => row[n - 1] = 3.,
            1 => {
                row[1023] = 0.;
                row[0] = -0.;
            }
            2 => {
                row[131072] = 7.;
                row[1024] = 7.;
            }
            3 => row[0] = f32::NAN,
            4 => row[n - 1] = f32::INFINITY,
            5 => row[26405] = f32::NEG_INFINITY,
            6 => row[n / 2] = 5.,
            _ => (),
        }
        expected[i] = if (3..=5).contains(&i) {
            u32::MAX
        } else {
            crate::best(row)
        };
    }
    logits.upload(&data)?;
    for count in 2..=8 {
        queue_best(&gpu, logits, dst.part(0, count * 260 * 4), count)?;
        let mut got = [0u32; 8];
        gpu.download("test.argmax", dst, &mut got[..count])?;
        assert_eq!(&got[..count], &expected[..count]);
    }
    Ok(())
}

#[test]
fn group_profile_requires_streaming_and_excludes_other_modes() {
    use clap::Parser;
    let parse = |flags: &[&str]| {
        crate::Cli::try_parse_from(
            [
                "spud",
                "resident",
                "--model",
                "pack",
                "--prompt",
                "test",
                "--rdna4",
                "--profile-groups",
                "trace.jsonl",
            ]
            .into_iter()
            .chain(flags.iter().copied()),
        )
    };
    assert!(parse(&["--stream-experts"]).is_ok());
    assert!(parse(&[]).is_err());
    for other in [
        "--profile-host",
        "--profile-ops",
        "--compare",
        "--check-restore",
    ] {
        assert!(parse(&["--stream-experts", other]).is_err());
    }
}

#[test]
fn ple_document_windows() {
    const END: u32 = 248044;
    let mut c = Cursor::START;
    for window in [
        [760, END, END],
        [6511, 760, END],
        [END, 6511, 760],
        [314, END, END],
        [248046, 314, END],
        [10, 248046, 314],
        [END, 10, 248046],
        [END, END, END],
        [16, END, END],
    ] {
        assert_eq!(c.consume(window[0]), window);
    }
    assert_eq!(c.pos, 9);
}

#[test]
fn stable_selection_preserves_tail() {
    let mut scores = [0.; 513];
    scores[512] = 4.;
    let mut expected: Vec<_> = (0..2044).collect();
    expected.extend(2048..2055);
    assert_eq!(selected(&scores, 2055), expected);
}

#[test]
fn negative_zero_ranks_below_zero() {
    let mut scores = [0.; 513];
    scores[0] = -0.;
    let expected: Vec<_> = (4..2052).collect();
    assert_eq!(selected(&scores, 2052), expected);
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_rms_q8_boundary() -> Result<()> {
    // Uniform dyadic samples make the reduction exact. The second gain
    // puts a normalized sample just above 4.5 codes at scale 1/32.
    let x = 0.375f32;
    let mut gain = [f32::from_bits(0x3e10_0022); 256];
    gain[0] = 127. / 32.;
    let inv = (x * x + 1e-6).sqrt().recip();
    assert_eq!(x * inv * gain[1] * 32., 4.5);
    assert!(x * (inv * gain[1]) * 32. > 4.5);
    let mut gpu = Gpu::open()?;
    let input = gpu.alloc(1024 * 4)?;
    let gains = gpu.alloc(256 * 4)?;
    let output = gpu.alloc(1024 * 4)?;
    let cache = gpu.alloc(1088)?;
    input.upload(&[x; 1024])?;
    gains.upload(&gain)?;
    operators::norm::fp32(&gpu, input, gains, output, 4, [256, 256, 0])?;
    store_q8(&gpu, output, cache, 0, 1)?;
    let mut group = [0u8; 34];
    cache.read(&mut group)?;
    assert_eq!(&group[2..4], &[127, 5]);
    // The DeltaNet output applies the same gain, followed by sigmoid(0).
    output.clear()?;
    launch!(gpu, c"delta_gate", 8, 128, input, output, gains);
    let mut head = [0f32; 128];
    input.read(&mut head)?;
    assert_eq!(head[1], x * (inv * gain[1]) * 0.5);
    Ok(())
}

pub(super) fn resident_options(extra: &[&str]) -> Result<Options> {
    use clap::Parser;
    let model = std::env::var("SPUD_TEST_MODEL")?;
    let args = ["spud", "resident", "--model", &model, "--tokens", "16"];
    let cli = crate::Cli::try_parse_from(args.iter().chain(extra))?;
    let crate::Command::Resident(options) = cli.command else {
        unreachable!()
    };
    Ok(options)
}

mod cache;
mod conv;
mod exchange;
mod gqa;
mod replay;
mod routing;
pub(super) mod steps;
