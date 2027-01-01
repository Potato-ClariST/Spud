//! CLI entrypoints for direct NemoChonk resident/decode invocations.
use super::*;
use crate::plan::Limits;

pub(in crate::resident) fn resident(
    source: &dyn WeightSource,
    tokens: &[u32],
    generate: usize,
    limits: &Limits,
    projector: Option<&super::super::vision::Projector>,
    images: Vec<super::super::vision::Image>,
) -> Result<()> {
    let mut rt = Runtime::configured(source, limits.ctx as usize, Some(limits))?;
    let visual = !images.is_empty();
    rt.images(projector, images, || false)?;
    // Raw diagnostics emit exactly the requested count. Image prompts use chat stops.
    let special = source.spec().special_tokens;
    let n = tokens.len();
    let sequence::Generated {
        ids: out,
        prefill,
        elapsed,
        lookup,
    } = sequence::generate(&mut rt, tokens, generate, limits.ngram, |id| {
        visual && (id == special.eos || id == special.end)
    })?;
    if visual {
        println!(
            "{}",
            serde_json::json!({
                "prompt_tokens": n, "generated":out, "text": sequence::decode_text(source, &out)?
            })
        );
    }
    eprintln!(
        "NemoChonk resident {}",
        serde_json::json!({
            "prompt": n,"prefill_s":prefill,"decode_s":elapsed,"speculation":lookup.mode(),"lookup":lookup,
            "generated": out.len(),
            "tokens": out,
            "traffic": {
                "vram_hits": rt.traffic.vram_hits,
                "mapped_hits": rt.traffic.mapped_hits,
                "pageable_hits": rt.traffic.pageable_hits,
                "mapped_bytes": rt.traffic.mapped_bytes,
                "pageable_bytes": rt.traffic.pageable_bytes,
            },
            "gpu_allocated": rt.allocated(),
            "peaks": rt.peaks,
        })
    );
    Ok(())
}
