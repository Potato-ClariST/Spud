use super::*;
pub(crate) fn decode(
    model: &dyn WeightSource,
    ids: &[u32],
    generate: usize,
    compare: bool,
) -> Result<()> {
    let ctx = ids.len() + generate;
    run_decode(
        model,
        ids,
        generate,
        compare,
        Runtime::load(model, ctx)?,
        false,
    )
}

pub(in crate::resident) fn resident(
    model: &dyn WeightSource,
    ids: &[u32],
    generate: usize,
    compare: bool,
    limits: &crate::plan::Limits,
    projector: Option<&super::super::vision::Projector>,
    images: Vec<super::super::vision::Image>,
) -> Result<()> {
    ensure!(
        limits.kernels.kv_v == crate::plan::KvValue::Q8 && limits.kv_k == "q8",
        "dense requires Q8/Q8"
    );
    let mut rt = Runtime::configured(model, limits.ctx as usize, Some(limits))?;
    rt.images(projector, images, || false)?;
    run_decode(model, ids, generate, compare, rt, limits.ngram)
}

fn run_decode(
    model: &dyn WeightSource,
    ids: &[u32],
    generate: usize,
    compare: bool,
    mut rt: Runtime,
    ngram: bool,
) -> Result<()> {
    let ctx = rt.ctx;
    ensure!(!compare, "transformer comparisons use stock llama.cpp");
    let special = model.spec().special_tokens;
    let terminal = |id| id == special.eos || id == special.end;
    let sequence::Generated {
        ids: generated,
        prefill,
        elapsed,
        lookup,
    } = sequence::generate(&mut rt, ids, generate, ngram, terminal)?;
    println!(
        "{}",
        serde_json::json!({"schema":1,"quantized":true,"ctx":ctx,"kv_k":"q8","kv_v":"q8","speculation":lookup.mode(),"lookup":lookup,
        "prompt_tokens":ids.len(),"generated":generated,"text":sequence::decode_text(model, &generated)?,
        "peaks":rt.peaks,"gpu_allocated":rt.gpu.bytes,
        "prefill_s":prefill,"prefill_tps":ids.len() as f64/prefill,
        "decode_tps":(generated.len()>1 && elapsed>0.).then(||(generated.len()-1) as f64/elapsed)})
    );
    Ok(())
}
