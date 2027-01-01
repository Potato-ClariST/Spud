//! Independent Qwen4 layer accounting for the plan report. No placement decisions.
use super::*;
use std::collections::BTreeMap;

const LAYERS: usize = 40;
const EXPERTS: u64 = 256;

#[derive(Default, Serialize, Clone, Copy)]
struct Cache {
    key: u64,
    value: u64,
    index_completed: u64,
    index_pending: u64,
}

fn cache(ctx: u64, format: KvValue) -> Result<Cache> {
    let (key, value) = format.layout().bytes(ctx)?;
    Ok(Cache {
        key,
        value,
        index_completed: ctx / 4 * 128 * 4,
        index_pending: 128 * 4,
    })
}

#[derive(Default, Serialize)]
struct Layer {
    layer: usize,
    decoder: u64,
    experts: u64,
    gpu_expert_bytes: u64,
    host_expert_bytes: u64,
    host_mirror_bytes: u64,
    #[serde(flatten)]
    cache: Cache,
    recurrence: u64,
    convolution: u64,
    ple_convolution: u64,
    verify_states: u64,
}

fn sum(bytes: impl IntoIterator<Item = u64>) -> Result<u64> {
    bytes
        .into_iter()
        .try_fold(0, u64::checked_add)
        .context("audit byte count overflow")
}

pub(super) fn audit(
    tensors: &[Tensor],
    ctx: u64,
    weights: &Weights,
    p: &Placement,
) -> Result<Value> {
    let mut layers: Vec<_> = (0..LAYERS)
        .map(|layer| Layer {
            layer,
            ..Layer::default()
        })
        .collect();
    let (mut global_decoder, mut mtp, mut ple, mut vision) = (0, 0, 0, 0);
    for t in tensors {
        let target = match t.role {
            Role::Ple => &mut ple,
            Role::Vision => &mut vision,
            Role::Mtp => &mut mtp,
            Role::Decoder if !t.name.starts_with("blk.") => &mut global_decoder,
            Role::Decoder | Role::Expert => {
                let id: usize = t.name.split('.').nth(1).context("missing layer")?.parse()?;
                let row = layers.get_mut(id).context("invalid target layer")?;
                if t.role == Role::Expert {
                    ensure!(
                        t.stored_bytes.is_multiple_of(EXPERTS),
                        "partial expert matrix"
                    );
                    &mut row.experts
                } else {
                    &mut row.decoder
                }
            }
        };
        *target = sum([
            *target,
            if t.role == Role::Decoder {
                super::slab_stride(t.stored_bytes)?
            } else {
                t.stored_bytes
            },
        ])?;
    }

    let active = weights.active_mtp != 0;
    let versions = match (active || weights.ngram, weights.wide_draft) {
        (false, _) => 0,
        (true, false) => 3,
        (true, true) => 6,
    };
    let dflash_gpu = 0;
    #[cfg(feature = "dflash-eval")]
    let (versions, dflash_gpu) = if let Some(bytes) = weights.dflash {
        (
            crate::resident::dflash::WIDTH as u64,
            crate::resident::dflash::gpu_bytes(bytes, p.reserve.prefill_tile),
        )
    } else {
        (versions, dflash_gpu)
    };
    let mut target_cache = cache(ctx, p.kernels.kv_v)?;
    let mut paging = 0;
    if p.reserve.basin_host != 0 {
        ensure!(
            p.kernels.kv_v == KvValue::Q8 && ctx > basin::HOT as u64 && ctx <= basin::CTX as u64
        );
        ensure!(p.reserve.basin_host == basin::host(ctx));
        let local = cache(basin::LOCAL as u64, KvValue::Q8)?;
        target_cache.key = local.key;
        target_cache.value = local.value;
        paging = ctx * basin::ROW as u64 + 10 * basin::STATE as u64;
    }
    let low = p.mirror_from.unwrap_or(p.gpu_experts);
    ensure!(low <= p.gpu_experts && p.gpu_experts <= LAYERS * EXPERTS as usize);
    for row in &mut layers {
        // Expert ID advances only after visiting every layer once.
        let count =
            |prefix: usize| (prefix / LAYERS + usize::from(row.layer < prefix % LAYERS)) as u64;
        let triple = row.experts / EXPERTS;
        row.gpu_expert_bytes = p.layer_experts(row.layer) as u64 * triple;
        row.host_expert_bytes = row.experts - row.gpu_expert_bytes;
        row.host_mirror_bytes = if p.mirror_from.is_some() {
            row.gpu_expert_bytes - count(low) * triple
        } else {
            0
        };
        if row.layer % 4 == 3 {
            row.cache = target_cache;
        } else {
            row.recurrence = 32 * 128 * 128 * 4;
            row.convolution = 3 * 8192 * 4;
            if row.layer == 1 {
                row.ple_convolution = 9 * 8192 * 4;
            }
        }
        // Only mutable state gets a copy for each verification outcome.
        row.verify_states = versions
            * (row.recurrence + row.convolution + row.ple_convolution + row.cache.index_pending);
    }

    let total = |f: fn(&Layer) -> u64| sum(layers.iter().map(f));
    let decoder = sum([global_decoder, total(|l| l.decoder)?])?;
    let experts = total(|l| l.experts)?;
    let gpu = total(|l| l.gpu_expert_bytes)?;
    let host = total(|l| l.host_expert_bytes)?;
    let mirror = total(|l| l.host_mirror_bytes)?;
    let key = total(|l| l.cache.key)?;
    let value = total(|l| l.cache.value)?;
    let (q8, q4, nvfp4) = match p.kernels.kv_v {
        KvValue::Q8 => (sum([key, value, paging])?, 0, 0),
        KvValue::Q4 => (key, value, 0),
        KvValue::Nvfp4 => (0, 0, sum([key, value])?),
    };
    let index = total(|l| l.cache.index_completed + l.cache.index_pending)?;
    let recurrence = total(|l| l.recurrence)?;
    let convolution = total(|l| l.convolution + l.ple_convolution)?;
    let verify = total(|l| l.verify_states)?;
    let (mtp_weights, inactive_mtp, draft) = if active {
        (mtp, 0, cache(ctx, KvValue::Q8)?)
    } else {
        (0, mtp, Cache::default())
    };
    let mtp_cache = sum([
        draft.key,
        draft.value,
        draft.index_completed,
        draft.index_pending,
    ])?;
    // Borrowed slots alias KV, index or scratch. Dedicated replicas have their own allocation.
    let slots = p.balance.map_or(0, |b| b.dedicated_slots);
    let slot_bytes = |count: usize| {
        (count as u64)
            .checked_mul(balance::TRIPLE as u64)
            .context("replica bytes overflow")
    };
    let dedicated = slot_bytes(slots)?;
    let r = &p.reserve;
    let workspace = workspace::Workspace::partition(r, p.kernels)?;
    let scratch = workspace.reserved_bytes()?;
    let loans = p
        .balance
        .map(|split| workspace.loans(ctx, split.protected_tokens, p.kernels.kv_v, LAYERS / 4))
        .transpose()?;
    let scratch_slots = loans.as_ref().map(workspace::Loans::scratch_slots);

    // Only entries in these two ledgers contribute to required bytes. The
    // borrowed tails, mapped GPU addresses and staging slots below are views.
    // In particular, a transfer consumes one buffer on each side, not an
    // additional allocation for each queued copy.
    let gpu_charges = BTreeMap::from([
        (
            "decoder",
            decoder
                .checked_sub(p.mapped_embedding)
                .context("embedding exceeds decoder")?,
        ),
        ("experts", gpu),
        ("kv", sum([key, value])?),
        ("basin_stage_and_state", paging),
        ("index", index),
        ("recurrence", recurrence),
        ("convolution", convolution),
        ("verify_states", verify),
        ("mtp_weights", mtp_weights),
        ("mtp_cache", mtp_cache),
        ("dedicated", dedicated),
        ("scratch", scratch),
        ("pageable_staging", p.spill_device),
        ("dflash", dflash_gpu),
    ]);
    let host_experts = sum([host, mirror])?;
    let mapped_mirror = if p.kernels.device_routing { mirror } else { 0 };
    let mapped = if !p.expert_tiers.is_empty() {
        ensure!(p.expert_tiers.len() == layers.len());
        let mut mapped = 0;
        for (row, range) in layers.iter().zip(&p.expert_tiers) {
            let width = row.experts / EXPERTS;
            ensure!(
                range.vram_experts + range.mapped_experts + range.pageable_experts
                    == EXPERTS as usize
            );
            ensure!(range.vram_experts as u64 * width == row.gpu_expert_bytes);
            mapped += range.mapped_experts as u64 * width;
        }
        ensure!(
            decoder - p.mapped_embedding + gpu + mtp_weights == p.weight_tiers.vram
                && mapped + p.mapped_embedding == p.weight_tiers.mapped
                && host - mapped == p.weight_tiers.pageable
                && mapped + mapped_mirror + p.mapped_embedding <= p.shared_weight_limit
        );
        mapped + mapped_mirror
    } else if p.kernels.device_routing {
        host_experts
    } else {
        0
    };
    let pinned_exchange = r.prefill_tile * EXCHANGE_FLOATS * 4;
    // Exchange::new may fall back to blocking copies. Keep the optional
    // mailbox as a reservation even if the runtime cannot map it.
    let mailbox = u64::from(p.kernels.rdna4) * EXCHANGE_FLOATS * 4;
    if let Some(shared) = weights.shared {
        let status = if p.kernels.device_routing {
            LAYERS as u64 * 3 * 8 * 4
        } else {
            0
        };
        let pinned = sum([
            pinned_exchange,
            mailbox,
            status,
            r.basin_host,
            r.host_staging,
            p.spill_host,
        ])?;
        let used = sum([mapped, p.mapped_embedding, pinned])?;
        ensure!(
            used == p.shared_required
                && shared.physical.map_or(0, |n| used.saturating_sub(n)) == p.shared_deficit,
            "shared memory accounting mismatch"
        );
    }
    let host_other = r
        .host_scratch
        .checked_sub(sum([
            pinned_exchange,
            mailbox,
            r.basin_host,
            r.host_staging,
            p.spill_host,
            r.vision_host,
        ])?)
        .context("staging and exchange exceed host scratch")?;
    let host_charges = BTreeMap::from([
        ("mapped_embedding", p.mapped_embedding),
        ("mapped_experts", mapped),
        ("pageable_experts", host_experts - mapped),
        ("pinned_exchange", pinned_exchange),
        ("optional_mapped_mailbox", mailbox),
        ("pinned_staging", r.host_staging),
        ("pinned_target_kv", r.basin_host),
        ("spill_upload", p.spill_host),
        ("vision", r.vision_host),
        ("other_scratch_and_headroom", host_other),
        ("ple_cache_and_staging", r.ple_cache_and_staging),
    ]);
    let gpu_required = sum(gpu_charges.values().copied())?;
    let host_required = sum(host_charges.values().copied())?;

    let mut totals = BTreeMap::new();
    let mut deltas = BTreeMap::new();
    for (field, actual, planned) in [
        ("decoder", decoder, weights.decoder),
        ("experts", experts, weights.experts),
        ("ple_on_disk", ple, weights.ple_on_disk),
        ("vision_on_disk", vision, weights.vision_on_disk),
        ("active_mtp", mtp_weights, weights.active_mtp),
        ("inactive_mtp", inactive_mtp, weights.inactive_mtp),
        ("gpu_expert_bytes", gpu, p.gpu_expert_bytes),
        (
            "host_expert_bytes",
            host,
            weights
                .experts
                .checked_sub(p.gpu_expert_bytes)
                .context("invalid GPU prefix")?,
        ),
        (
            "host_mirror_bytes",
            mirror,
            p.gpu_expert_bytes
                .checked_sub(*weights.prefix.get(low).context("missing expert prefix")?)
                .context("invalid mirror prefix")?,
        ),
        ("kv_q8", q8, r.kv_q8),
        ("kv_q4", q4, r.kv_q4),
        ("kv_nvfp4", nvfp4, r.kv_nvfp4),
        ("index", index, r.index),
        ("recurrence", recurrence, r.recurrence),
        ("convolution", convolution, r.convolution),
        ("verify_states", verify, r.verify_states),
        ("mtp_weights", mtp_weights, r.mtp_weights),
        ("mtp_cache", mtp_cache, r.mtp_cache),
        #[cfg(feature = "dflash-eval")]
        ("dflash_gpu", dflash_gpu, r.dflash_gpu),
        ("gpu_scratch", scratch, r.gpu_scratch),
        (
            "dedicated_bytes",
            dedicated,
            p.balance.map_or(0, |b| b.dedicated_bytes),
        ),
        (
            "balanced_scratch_capacity",
            slot_bytes(scratch_slots.unwrap_or(0))?,
            slot_bytes(p.balance.map_or(0, |b| b.scratch_slots))?,
        ),
        (
            "balanced_kv_capacity",
            slot_bytes(loans.as_ref().map_or(0, |l| l.kv.slots))?,
            slot_bytes(p.balance.map_or(0, |b| b.kv_slots))?,
        ),
        (
            "balanced_index_capacity",
            slot_bytes(loans.as_ref().map_or(0, |l| l.index.slots))?,
            slot_bytes(p.balance.map_or(0, |b| b.index_slots))?,
        ),
        ("gpu_required", gpu_required, p.gpu_required),
        ("host_required", host_required, p.host_required),
    ] {
        totals.insert(field, actual);
        deltas.insert(
            field,
            i64::try_from(i128::from(actual) - i128::from(planned))?,
        );
    }
    // These are the ordering requirements of Transfer and Runtime::recall,
    // not observed events. Non-balanced runtime loans are request-dependent.
    let staging = (workspace.stage_slots > 0).then(|| {
        json!({
            "host_rewrite_after":"copy_stream_sync", "device_read_after":"ready",
            "device_rewrite_after":"used",
            "copy_stream_by_slot":(0..workspace.stage_slots)
                .map(|slot| slot % workspace.copy_streams).collect::<Vec<_>>(),
        })
    });
    let aliases = loans.as_ref().map(|views| {
        json!({
            "lifetime":"lend_on_to_recall", "before_lend_and_recall":"device_sync",
            "extra_bytes":0, "slot_bytes":balance::TRIPLE, "views":views,
        })
    });
    Ok(json!({
        "schema": 1, "units": "bytes", "matches": deltas.values().all(|&d| d == 0),
        "delta_basis": "audit minus plan", "deltas": deltas, "totals": totals,
        "layers": layers, "global_decoder": global_decoder, "verify_versions": versions,
        "mtp": {"weights": mtp_weights, "q8_cache": draft}, "dedicated_slots": slots,
        "shared": {
            "source": "reused planner estimates", "measured_peaks": false,
            "resources": {
                "scope":"placement_reservations", "events_observed":false,
                "gpu":gpu_charges, "host":host_charges,
                "staging_reuse":staging, "balanced_loans":aliases,
                "prompt_loan":p.kernels.prefill_loan.then(|| json!({
                    "lifetime":"cold_prompt_only", "device_fence":"before_and_after",
                    "extra_gpu_bytes":0, "host_bytes_in_scratch":workspace::prompt_host_extra(r.prefill_tile),
                    "kv_banks":workspace::PROMPT_BANKS,
                })),
            },
            "gpu_scratch": r.gpu_scratch, "host_scratch": r.host_scratch,
            "workspace": workspace, "balanced_scratch_slots": scratch_slots,
            "gpu_staging_included": r.expert_staging, "host_staging_included": r.host_staging,
            "vision_included_in_host_scratch": r.vision_host,
            "ple_cache_and_staging": r.ple_cache_and_staging, "dflash_gpu": dflash_gpu,
        },
    }))
}

pub(super) fn audit_model(
    spec: &spud_format::ModelSpec,
    inv: &tiers::Inventory,
    plan: &tiers::ModelPlan,
    limits: tiers::Budget,
) -> Result<Value> {
    let mut actual = tiers::Bytes::default();
    let [base, draft] = if plan.mapped_embeddings {
        inv.embeddings
    } else {
        [0, 0]
    };
    actual.add(tiers::LayerTier::Mapped, base + draft)?;
    actual.add(plan.globals, inv.globals - base)?;
    ensure!(
        plan.layers.len() == spec.num_layers
            && inv.layers.len() == spec.num_layers
            && inv.triples.len() == spec.num_layers
    );
    ensure!(
        plan.experts.len()
            == if spec.num_experts() == 0 {
                0
            } else {
                spec.num_layers
            }
    );
    for (i, &tier) in plan.layers.iter().enumerate() {
        actual.add(
            tier,
            inv.layers[i] - if i + 1 == spec.num_layers { draft } else { 0 },
        )?;
        if spec.num_experts() > 0 && inv.triples[i] > 0 {
            let e = plan.experts.get(i).context("missing layer split")?;
            ensure!(e.vram_experts + e.mapped_experts + e.pageable_experts == spec.num_experts());
            for id in 0..spec.num_experts() {
                actual.add(e.tier(u16::try_from(id)?)?, inv.triples[i])?;
            }
        }
    }
    let total = inv.globals as u128
        + inv.layers.iter().map(|&n| n as u128).sum::<u128>()
        + spec.num_experts() as u128 * inv.triples.iter().map(|&n| n as u128).sum::<u128>();
    let gpu = sum([actual.vram, plan.overhead.gpu, plan.draft_gpu])?;
    let host = sum([actual.mapped, actual.pageable, plan.overhead.host])?;
    let total = u64::try_from(total)?;
    let deltas = [
        ("weights", total.abs_diff(plan.weights.total()?)),
        ("gpu", gpu.abs_diff(plan.gpu_required)),
        ("host", host.abs_diff(plan.host_required)),
        ("vram", actual.vram.abs_diff(plan.weights.vram)),
        ("mapped", actual.mapped.abs_diff(plan.weights.mapped)),
        ("pageable", actual.pageable.abs_diff(plan.weights.pageable)),
    ]
    .into_iter()
    .collect::<BTreeMap<_, _>>();
    let matches = deltas.values().all(|&n| n == 0);
    let shadows: u64 = plan
        .cache_slots
        .iter()
        .zip(&inv.triples)
        .map(|(&n, &b)| n as u64 * b)
        .sum();
    ensure!(shadows == plan.shadow_bytes && shadows <= plan.overhead.host);
    ensure!(
        matches
            && actual.mapped + if plan.mapped_shadows { shadows } else { 0 } <= limits.mapped
            && gpu <= limits.gpu
            && host <= limits.host,
        "three-tier shadow discrepancy"
    );
    let layers = inv
        .layers
        .iter()
        .zip(&plan.layers)
        .enumerate()
        .map(|(i, (&bytes, tier))| json!({"layer":i,"tier":tier,"bytes":bytes}))
        .collect::<Vec<_>>();
    if spec.dense_rules.is_some() {
        let o = plan.overhead;
        ensure!(
            o.index == 0
                && o.ple == 0
                && o.recurrence == 0
                && o.routing == 0
                && o.gpu == o.kv + o.scratch + o.pending + o.staging,
            "incorrect dense overhead"
        );
    }
    Ok(
        json!({"matches":matches,"units":"bytes","deltas":deltas,"totals":{"gpu":gpu,"host":host,"weights":total},
        "tiers":actual,"globals":inv.globals,"layers":layers,"overhead":plan.overhead}),
    )
}
#[cfg(test)]
mod tests;
