//! Test actual target dispatch after loading, with a short deterministic prefix.
//! Host submission counters are evidence of launches, not GPU time.
use super::*;
use crate::ops::sample::{Draw, GREEDY};
use crate::resident::sequence::Device;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub(in crate::resident) const CTX: usize = 8192;
const IDS: &[u32] = &[760, 6511, 314, 198, 9338, 369, 16];
const DRAW: Draw = Draw {
    temp: 0.7,
    top: 20,
    mass: 0.9,
    minimum: 0.,
    uniform: 0.625,
};

pub(in crate::resident) fn direct_model() -> Result<(Model, crate::plan::Limits)> {
    use clap::Parser;
    let path = std::env::var("SPUD_PPL_MODEL")?;
    let model = Model::open(std::path::Path::new(&path), false)?;
    let crate::Command::Plan(opts) = crate::Cli::try_parse_from([
        "spud",
        "plan",
        "--model",
        &path,
        "--ctx",
        &CTX.to_string(),
        "--gpu-mib",
        "11500",
        "--prefill-chunk",
        "512",
        "--host-headroom-mib",
        "2048",
    ])?
    .command
    else {
        unreachable!()
    };
    Ok((model, opts.limits))
}

fn check(g: &Gpu, model: &str, phase: &str, groups: &[&[&str]]) -> Result<()> {
    let mut probe = g
        .diagnostics
        .submissions
        .as_ref()
        .context("submissions")?
        .borrow_mut();
    let costs = serde_json::to_value(std::mem::take(&mut *probe))?;
    let mut symbols = BTreeMap::new();
    for group in costs.as_object().unwrap().values() {
        for (name, kernel) in group["kernels"].as_object().unwrap() {
            *symbols.entry(name).or_insert(0u64) += kernel["launches"].as_u64().unwrap();
        }
    }
    eprintln!(
        "OPERATORS {model} {phase} {}",
        serde_json::to_string(&symbols)?
    );
    for choices in groups {
        ensure!(
            choices.iter().any(|&op| symbols
                .iter()
                .any(|(name, &n)| name.as_str() == op && n > 0)),
            "{model} {phase}: missing {choices:?}"
        );
    }
    if model == "nano" {
        ensure!(
            !symbols
                .keys()
                .any(|x| x.as_str() == "op_rope" || x.as_str() == "dec_position128"),
            "NoPE target must not rotate Q/K"
        );
    }
    Ok(())
}

pub(in crate::resident) fn direct(rt: &mut impl Device, model: &str) -> Result<()> {
    rt.ingest(IDS, true, || false)?;
    let mut logits = vec![0.; rt.scores().row.size() / 4];
    rt.read_logits(&mut logits)?;
    let mut digest = Sha256::new();
    for x in &logits {
        digest.update(x.to_le_bytes());
    }
    let g = rt.scores().gpu;
    let mut groups: Vec<&[&str]> = vec![&["merge_splits"], &["norm_rows"]];
    if model == "muse" {
        groups.extend([&["op_rope"][..], &["op_attn_128", "op_wave_128"][..]]);
    } else {
        groups.extend([
            &["op_route_biased"][..],
            &["op_attn_256", "op_wave_256"][..],
            &["op_gdp_out_norm"][..],
        ]);
    }
    check(g, model, "prompt", &groups)?;
    let best = rt.sample(GREEDY)?;
    ensure!(best == crate::best(&logits), "wrong greedy token");
    check(
        g,
        model,
        "greedy",
        &[&["op_top", "dec_greedy_top"], &["op_draw", "dec_greedy_id"]],
    )?;
    let sampled = rt.sample(DRAW)?;
    check(
        g,
        model,
        "topk",
        &[&["op_top", "op_top_decode"], &["op_draw"]],
    )?;
    eprintln!(
        "OP_RESULT {model} {} {best} {sampled}",
        hex::encode(digest.finalize())
    );
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and SPUD_TEST_MODEL with its PLE"]
fn shared_steps_qwen4() -> Result<()> {
    let opts = resident_options(&[
        "--ctx",
        "8192",
        "--gpu-mib",
        "11500",
        "--threads",
        "8",
        "--rdna4",
        "--stream-experts",
        "--prefill-chunk",
        "512",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let (p, threads) = plan::resident(&pack, &opts.limits)?;
    let mut rt = Runtime::load(Gpu::open()?, &pack, &p, CTX, threads)?;
    rt.gpu.diagnostics.submissions = Some(Default::default());
    let mut cursor = Cursor::START;
    rt.chunk(&pack, &mut cursor, IDS, false, None, || Ok(()))?;
    let mut best = 0;
    rt.forward(
        &pack,
        &mut cursor,
        (&[198], &[]),
        Prediction::Greedy(&mut best),
        None,
        || Ok(()),
    )?;
    check(
        &rt.gpu,
        "qwen4",
        "greedy",
        &[
            &["rotate"],
            &["norm_rows"],
            &["merge_splits", "gqa8_merge_pack"],
            &["decode_argmax"],
        ],
    )?;
    let sampler = DeviceSampler {
        params: &|_| DRAW,
        penalties: (0., 0.),
        generated: &[],
    };
    let mut result = [0];
    rt.forward(
        &pack,
        &mut cursor,
        (&[best], &[]),
        Prediction::DeviceDraw(sampler, &mut result),
        None,
        || Ok(()),
    )?;
    check(
        &rt.gpu,
        "qwen4",
        "topk",
        &[&["op_top_rows"], &["op_draw_rows"]],
    )?;
    eprintln!("OP_RESULT qwen4 NA {best} {}", result[0]);
    Ok(())
}
