//! Exact byte counts in allocation order. Independent of model family.
use super::*;

/// Native row width and logical window for each dense attention layer.
/// The same layout feeds capacity planning and device allocation.
pub(crate) fn kv_layout(spec: &spud_format::ModelSpec) -> Result<Vec<(usize, usize)>> {
    use spud_format::LayerKind;
    let rules = spec
        .dense_rules
        .as_ref()
        .context("missing transformer rules")?;
    ensure!(
        rules.graph.layers.len() == spec.layer_kinds.len(),
        "KV layer count mismatch"
    );
    rules
        .graph
        .layers
        .iter()
        .zip(&spec.layer_kinds)
        .map(|(layer, kind)| {
            let window = match *kind {
                LayerKind::SlidingWindowAttention { window } if window != 0 => window,
                LayerKind::GlobalAttention => 0,
                _ => bail!("invalid attention type"),
            };
            Ok((layer.row_bytes(), window))
        })
        .collect()
}

pub(crate) fn buffers(
    spec: &spud_format::ModelSpec,
    tile: impl Into<tiers::Tile>,
) -> Result<[usize; 13]> {
    buffers_for(spec, tile.into(), 3)
}

/// Verification preserves 128 attention partitions per input row.
#[cfg(feature = "hip")]
pub(crate) fn verification_buffers(
    spec: &spud_format::ModelSpec,
    rows: usize,
) -> Result<[usize; 13]> {
    buffers_for(spec, rows.into(), rows.max(3))
}

fn buffers_for(
    spec: &spud_format::ModelSpec,
    tile: tiers::Tile,
    verify: usize,
) -> Result<[usize; 13]> {
    let tiers::Tile {
        rows: tile, half, ..
    } = tile;
    let rules = spec
        .dense_rules
        .as_ref()
        .context("missing transformer rules")?;
    let layers = &rules.graph.layers;
    let spud_format::FfnSpec::Dense { intermediate: f } = spec.ffn else {
        bail!("expected dense FFN")
    };
    let h = spec.hidden_size;
    let q = layers
        .iter()
        .map(|a| a.heads * a.dim)
        .max()
        .context("missing heads")?;
    let kv = layers.iter().map(|a| a.kv * a.dim).max().unwrap();
    let partial = layers.iter().map(|a| a.heads * (a.dim + 2)).max().unwrap();
    // Q8_1 rows with a guard, or FP16 rows.
    let operand = |k: usize| {
        let q8 = (tile + 64) * k.div_ceil(32) * 36;
        if half { q8.max(tile * k * 2) } else { q8 }
    };
    let pack = operand(h.max(q).max(f));
    ensure!(tile > 0 && tile <= 4096 && tile * h.max(q).max(f) <= u32::MAX as usize);
    Ok([
        tile * 4,
        tile * h * 4,
        tile * h * 4,
        tile * h * 4,
        tile * q * 4,
        tile * kv * 4,
        tile * kv * 4,
        (tile * q.max(f) * 4).max(operand(h)),
        tile * q.max(f) * 4,
        (tile.max(128 * verify) * partial * 4)
            .max(pack)
            .max(16 * 1024 * 8),
        spec.vocab_size * 4,
        layers.len() * 24,
        // At least one row for a graph without rotary layers.
        (rope_kinds(rules).len().max(1) * tile * layers.iter().map(|a| a.rotary).max().unwrap())
            .max(4)
            * 4,
    ])
}

/// The first layer of every distinct rotary schedule.
pub(crate) fn rope_kinds(rules: &spud_format::DenseRules) -> Vec<usize> {
    let mut kinds: Vec<usize> = vec![];
    for (i, layer) in rules.graph.layers.iter().enumerate() {
        if rules.positions[i] != spud_format::PositionEncoding::NoPe
            && !kinds.iter().any(|&k| same_rope(rules, k, i))
        {
            kinds.push(i);
        }
        debug_assert!(layer.rotary <= layer.dim);
    }
    kinds
}

pub(crate) fn same_rope(rules: &spud_format::DenseRules, a: usize, b: usize) -> bool {
    let key = |i: usize| {
        let l = rules.graph.layers[i];
        (
            rules.positions[i],
            l.rotary,
            l.dim,
            l.base.to_bits(),
            l.frequencies,
        )
    };
    key(a) == key(b)
}
