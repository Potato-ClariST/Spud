//! Development-only teacher forcing. Collect all rows, including rows where
//! a real proposal would have been rejected. No greedy result is inferred here.
use super::*;
use std::{
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
};

#[test]
#[ignore = "requires gfx1201, SPUD_TEST_MODEL, SPUD_PPL_DIR and SPUD_PPL_LOGITS"]
fn trial_teacher_forced_windows() -> Result<()> {
    let dir = PathBuf::from(env::var("SPUD_PPL_DIR")?);
    let output = PathBuf::from(env::var("SPUD_PPL_LOGITS")?);
    let tokens: Vec<u32> = serde_json::from_slice(&fs::read(dir.join("sample.tokens"))?)?;
    ensure!(!tokens.is_empty() && tokens.len().is_multiple_of(512));
    let opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "4096",
        "--gpu-mib",
        "12500",
        "--gpu-experts",
        "2700",
        "--prefill-chunk",
        "2048",
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
        "--mtp-2",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let (plan, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
    let mut rt = Runtime::load(Gpu::open()?, &pack, &plan, 4096, threads)?;
    let mut mtp = Mtp::load(&mut rt, &pack, &plan, Vocabulary::Full, opts.depth)?
        .context("MTP windows unavailable")?;
    ensure!(rt.top20_temperature.is_none());
    let mut scores = BufWriter::new(File::create_new(&output)?);
    let mut routes = BufWriter::new(File::create_new(output.with_extension("routes"))?);
    let mut raw = Vec::with_capacity(VOCAB as usize * 4);
    let serial = env::var_os("SPUD_TRIAL_SERIAL").is_some_and(|v| v == "1");
    let mut count = 0;
    for block in tokens.as_chunks::<512>().0 {
        let mut cursor = Cursor::START;
        rt.cache.mutable().clear()?;
        rt.chunk(&pack, &mut cursor, &block[..256], false, None, || Ok(()))?;
        for start in (256..511).step_by(3) {
            let expected = &block[start + 1..start + 4];
            let inputs = &block[start..start + 3];
            if serial {
                for &id in inputs {
                    let logits = rt.step(&pack, &mut cursor, id, true, None)?;
                    ensure!(logits.len() == VOCAB as usize);
                    raw.clear();
                    raw.extend(logits.iter().flat_map(|x| x.to_le_bytes()));
                    scores.write_all(&raw)?;
                    count += 1;
                }
                continue;
            }
            let mut draw = |row: &mut [f32], prefix: &[u32]| {
                assert_eq!(row.len(), VOCAB as usize);
                assert_eq!(prefix, &expected[..prefix.len()]);
                raw.clear();
                raw.extend(row.iter().flat_map(|x| x.to_le_bytes()));
                scores.write_all(&raw).expect("write teacher-forced logits");
                count += 1;
                expected[prefix.len()]
            };
            let got = rt.verify_with_sampler(
                &pack,
                &mut cursor,
                inputs,
                &mut mtp.versions,
                Some(TargetSampler::Host(&mut draw)),
                || Ok(()),
            )?;
            ensure!(got == expected);
            let (host, _) = rt.routing.as_mut().context("missing expert selection")?;
            // The verdict download has fenced the coherent route records.
            // Store [position, layer, rank], independently of the window size.
            let rows = host.bytes().as_chunks::<12>().0;
            for pos in 0..3 {
                for layer in 0..40 {
                    let ids = &rows[layer * 3 + pos][4..12];
                    ensure!(
                        ids.iter().enumerate().all(|(i, x)| !ids[..i].contains(x)),
                        "duplicate expert ID"
                    );
                    routes.write_all(ids)?;
                }
            }
        }
    }
    scores.flush()?;
    routes.flush()?;
    ensure!(count == tokens.len() / 512 * 255);
    eprintln!("Teacher-forced {count} logits with {VOCAB} scores each, serial={serial}");
    Ok(())
}
