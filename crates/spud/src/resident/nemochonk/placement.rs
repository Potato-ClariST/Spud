//! Three-tier weight loader and slot-remappable expert pointer tables for NemoChonk.
use super::{budget::Room, *};
use crate::{
    plan::tiers::{self, LayerTier, ModelPlan},
    resident::gpu::HostWeights,
};
use serde_json::json;
use spud_format::{Tensor, graph::Role};
use std::{collections::HashMap, time::Instant};

pub(super) struct LayerWeights {
    pub dense: HashMap<String, Matrix>,
    pub expert_table: Option<moe_nc::ExpertTable>,
    pub _vram_owners: Vec<Span>,
    pub _mapped_owners: Vec<HostWeights>,
    pub pageable_up: Vec<u8>,
    pub pageable_down: Vec<u8>,
}

impl std::ops::Index<&str> for LayerWeights {
    type Output = Matrix;
    fn index(&self, name: &str) -> &Matrix {
        &self.dense[name]
    }
}

#[allow(dead_code)]
impl LayerWeights {
    pub fn has_ffn(&self) -> bool {
        self.dense.contains_key("ffn_norm")
    }
    pub fn is_moe(&self) -> bool {
        self.expert_table.is_some()
    }
    pub fn is_gdp(&self) -> bool {
        self.dense.contains_key("ssm_conv1d")
    }
}

pub(super) struct Loaded {
    pub embeddings: Vec<HostWeights>,
    pub globals: HashMap<String, Matrix>,
    pub layers: Vec<LayerWeights>,
    pub weights: tiers::Bytes,
}

fn strip_key(name: &str) -> String {
    let s = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, rest)| rest);
    s.trim_end_matches(".weight")
        .trim_end_matches(".bias")
        .to_owned()
}

fn stream_into_gpu(
    source: &dyn WeightSource,
    offset: u64,
    dst: Span,
    len: usize,
    buf: &mut [u8],
) -> Result<()> {
    let mut pos = 0usize;
    while pos < len {
        let n = buf.len().min(len - pos);
        source.read_range(offset + pos as u64, &mut buf[..n])?;
        dst.part(pos, n).upload(&buf[..n])?;
        pos += n;
    }
    Ok(())
}

fn stream_into_host(
    source: &dyn WeightSource,
    offset: u64,
    dst: &mut [u8],
    chunk: usize,
) -> Result<()> {
    let mut pos = 0usize;
    while pos < dst.len() {
        let n = chunk.min(dst.len() - pos);
        source.read_range(offset + pos as u64, &mut dst[pos..pos + n])?;
        pos += n;
    }
    Ok(())
}

fn load_dense_group(
    source: &dyn WeightSource,
    gpu: &mut Gpu,
    tensors: &[&Tensor],
    buf: &mut [u8],
    room: &mut Room<'_>,
    weights: &mut tiers::Bytes,
) -> Result<HashMap<String, Matrix>> {
    let total = tensors.iter().try_fold(0usize, |sum, t| -> Result<usize> {
        sum.checked_add(usize::try_from(crate::plan::slab_stride(t.stored_bytes)?)?)
            .context("weight slab too large")
    })?;
    if total == 0 {
        return Ok(HashMap::new());
    }
    room.check(gpu)?;
    let slab = gpu.alloc(total)?;
    weights.vram += total as u64;
    let mut off = 0usize;
    let mut map = HashMap::new();
    for &t in tensors {
        let len = t.stored_bytes as usize;
        let data = slab.part(off, len);
        stream_into_gpu(source, t.offset, data, len, buf)?;
        let key = if t.name.ends_with(".bias") {
            let s = t
                .name
                .strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .map_or(t.name.as_str(), |(_, r)| r);
            s.to_owned()
        } else {
            strip_key(&t.name)
        };
        let m = Matrix {
            data,
            enc: t.encoding,
            k: t.dims[0] as usize,
            n: t.dims.get(1).copied().unwrap_or(1) as usize,
        };
        ensure!(
            map.insert(key, m).is_none(),
            "duplicate tensor key {}",
            t.name
        );
        off += crate::plan::slab_stride(t.stored_bytes)? as usize;
    }
    ensure!(off == total);
    Ok(map)
}

type LoadedPair = (
    moe_nc::ExpertTable,
    Vec<Span>,
    Vec<HostWeights>,
    Vec<u8>,
    Vec<u8>,
);

#[allow(clippy::too_many_arguments)]
fn load_expert_pair(
    source: &dyn WeightSource,
    gpu: &mut Gpu,
    up_t: &Tensor,
    dn_t: &Tensor,
    #[cfg(feature = "matrix-trial")] mut order: Option<(
        crate::plan::hotset::Order,
        &mut startup::Preload,
    )>,
    split: tiers::Experts,
    slots: usize,
    n_exp: usize,
    buf: &mut [u8],
    room: &mut Room<'_>,
    weights: &mut tiers::Bytes,
) -> Result<LoadedPair> {
    ensure!(split.vram_experts + split.mapped_experts + split.pageable_experts == n_exp);
    let kernels = moe_nc::Kernels::new(up_t.encoding, dn_t.encoding)?;
    let up_b = (up_t.stored_bytes / n_exp as u64) as usize;
    let dn_b = (dn_t.stored_bytes / n_exp as u64) as usize;
    let v_n = split.vram_experts;
    let m_n = split.mapped_experts;
    let p_n = split.pageable_experts;
    let mut up_host = vec![0u64; n_exp];
    let mut dn_host = vec![0u64; n_exp];
    let mut vram_owners = Vec::new();
    let mut mapped_owners = Vec::new();

    if v_n > 0 {
        room.check(gpu)?;
        let bytes = (v_n * (up_b + dn_b)) as u64;
        let vu = gpu.alloc(v_n * up_b)?;
        let vd = gpu.alloc(v_n * dn_b)?;
        #[cfg(feature = "matrix-trial")]
        let from_shadow = order.is_some();
        #[cfg(not(feature = "matrix-trial"))]
        let from_shadow = false;
        if !from_shadow {
            stream_into_gpu(source, up_t.offset, vu, v_n * up_b, buf)?;
            stream_into_gpu(source, dn_t.offset, vd, v_n * dn_b, buf)?;
        }
        for i in 0..v_n {
            up_host[i] = u64::from(vu.part(i * up_b, up_b));
            dn_host[i] = u64::from(vd.part(i * dn_b, dn_b));
        }
        vram_owners.push(vu);
        vram_owners.push(vd);
        weights.vram += bytes;
    }
    // When the plan covers the extra pinned bytes the original VRAM suffix
    // and the ordinary mapped range have one contiguous immutable owner.
    let shadow = if room.plan.mapped_shadows { slots } else { 0 };
    let mapped_start = v_n - shadow;
    let mapped_n = m_n + shadow;
    if mapped_n > 0 {
        let live = room.check(gpu)?;
        let bytes = (mapped_n * (up_b + dn_b)) as u64;
        #[cfg(feature = "matrix-trial")]
        let staged = if order.is_some() {
            room.stage.take([up_t, dn_t])?
        } else {
            None
        };
        #[cfg(feature = "matrix-trial")]
        let needed = if staged.is_some() { 0 } else { bytes };
        #[cfg(not(feature = "matrix-trial"))]
        let needed = bytes;
        ensure!(
            tiers::Budget::live(&live, room.headroom).room(LayerTier::Mapped) >= needed,
            "insufficient host/non-local budget for mapped experts"
        );
        let ordinary = || -> Result<_> {
            let mut mu = HostWeights::new(mapped_n * up_b, true)?;
            let mut md = HostWeights::new(mapped_n * dn_b, true)?;
            stream_into_host(
                source,
                up_t.offset + (mapped_start * up_b) as u64,
                &mut mu,
                buf.len(),
            )?;
            stream_into_host(
                source,
                dn_t.offset + (mapped_start * dn_b) as u64,
                &mut md,
                buf.len(),
            )?;
            Ok((mu, md))
        };
        #[cfg(feature = "matrix-trial")]
        let (mu, md) = if let Some((o, loader)) = &mut order {
            ensure!(mapped_start == 0 && mapped_n == n_exp && v_n > 0);
            loader.mirrored(source, [up_t, dn_t], &vram_owners, o, gpu, staged)?
        } else {
            ordinary()?
        };
        #[cfg(not(feature = "matrix-trial"))]
        let (mu, md) = ordinary()?;
        let du = mu.device().context("missing mapped up ptr")?;
        let dd = md.device().context("missing mapped down ptr")?;
        for i in 0..m_n {
            up_host[v_n + i] = u64::from(du.part((shadow + i) * up_b, up_b));
            dn_host[v_n + i] = u64::from(dd.part((shadow + i) * dn_b, dn_b));
        }
        mapped_owners.push(mu);
        mapped_owners.push(md);
        room.held += bytes;
        weights.mapped += (m_n * (up_b + dn_b)) as u64;
    }
    let mut page_up = Vec::new();
    let mut page_dn = Vec::new();
    let page_slots = slots - shadow;
    if p_n + page_slots > 0 {
        let live = room.check(gpu)?;
        let bytes = ((p_n + page_slots) * (up_b + dn_b)) as u64;
        ensure!(
            tiers::Budget::live(&live, room.headroom).room(LayerTier::Pageable) >= bytes,
            "insufficient host RAM for pageable experts"
        );
        page_up.try_reserve_exact((p_n + page_slots) * up_b)?;
        page_up.resize(p_n * up_b, 0);
        page_dn.try_reserve_exact((p_n + page_slots) * dn_b)?;
        page_dn.resize(p_n * dn_b, 0);
        stream_into_host(
            source,
            up_t.offset + ((v_n + m_n) * up_b) as u64,
            &mut page_up,
            buf.len(),
        )?;
        stream_into_host(
            source,
            dn_t.offset + ((v_n + m_n) * dn_b) as u64,
            &mut page_dn,
            buf.len(),
        )?;
        weights.pageable += (p_n * (up_b + dn_b)) as u64;
        if page_slots > 0 {
            for (page, t, b) in [(&mut page_up, up_t, up_b), (&mut page_dn, dn_t, dn_b)] {
                page.resize((p_n + page_slots) * b, 0);
                stream_into_host(
                    source,
                    t.offset + ((v_n - slots) * b) as u64,
                    &mut page[p_n * b..],
                    buf.len(),
                )?;
            }
        }
        room.held += bytes;
    }
    let up_ptrs = gpu.alloc(n_exp * 8)?;
    let down_ptrs = gpu.alloc(n_exp * 8)?;
    let mut table = moe_nc::ExpertTable {
        kernels,
        cache: moe_nc::Cache::new(&up_host, &dn_host, v_n, slots),
        up_ptrs,
        down_ptrs,
        up_host,
        down_host: dn_host,
        vram: v_n,
        mapped: m_n,
        pageable: p_n,
        up_bytes: up_b,
        down_bytes: dn_b,
    };
    if slots > 0 || (p_n == 0 && m_n > 0 && room.plan.overhead.tile > 5) {
        // Collect prompt frequencies even with only borrowed slots.
        table.track();
        room.held += plan::nemochonk::cache_metadata(n_exp, slots.max(1));
    }
    if let Some(c) = &mut table.cache {
        c.backing(&mapped_owners, shadow, up_b, dn_b)?;
    }
    #[cfg(feature = "matrix-trial")]
    if let Some((o, _)) = order {
        table
            .cache
            .as_mut()
            .context("missing mirrored cache")?
            .install_order(&o.slots, &mut table.up_host, &mut table.down_host)?;
    }
    table.sync_ptrs()?;
    Ok((table, vram_owners, mapped_owners, page_up, page_dn))
}

pub(super) fn load_all(
    source: &dyn WeightSource,
    gpu: &mut Gpu,
    room: &mut Room<'_>,
    #[cfg(feature = "matrix-trial")] scratch: Span,
) -> Result<Loaded> {
    let plan = room.plan;
    let spec = source.spec();
    let n_layers = spec.num_layers;
    let n_exp = spec.num_experts();
    let mut globals_t = Vec::new();
    let mut embed = Vec::new();
    let mut layer_dense = vec![Vec::new(); n_layers];
    let mut layer_up: Vec<Option<&Tensor>> = vec![None; n_layers];
    let mut layer_dn: Vec<Option<&Tensor>> = vec![None; n_layers];
    for t in &source.inventory().tensors {
        if plan.mapped_embeddings
            && (t.name == "token_embd.weight" || t.name.ends_with(".nextn.token_embd.weight"))
        {
            embed.push(t);
        } else if let Some(rest) = t.name.strip_prefix("blk.") {
            let idx: usize = rest.split_once('.').context("layer key")?.0.parse()?;
            if t.role == Role::Expert {
                if t.name.ends_with("ffn_up_exps.weight") {
                    layer_up[idx] = Some(t);
                } else {
                    layer_dn[idx] = Some(t);
                }
            } else {
                layer_dense[idx].push(t);
            }
        } else {
            globals_t.push(t);
        }
    }
    // `Room::check` counts the plan's GPU bytes, so every group loaded here
    // must be part of them.
    ensure!(
        plan.globals == LayerTier::Vram && plan.layers.iter().all(|&t| t == LayerTier::Vram),
        "nemochonk non-expert weights must fit in VRAM"
    );
    let mut buf = vec![0u8; tiers::TRANSFER as usize];
    room.held += tiers::TRANSFER;
    let mut weights = tiers::Bytes::default();
    let mut globals = load_dense_group(source, gpu, &globals_t, &mut buf, room, &mut weights)?;
    let mut layers = Vec::with_capacity(n_layers);
    #[cfg(feature = "matrix-trial")]
    let mut prior = room.prior.map(|(h, _)| h.chunks_exact(n_exp));
    #[cfg(feature = "matrix-trial")]
    let mut preload = startup::Preload::new(
        room.prior
            .is_some_and(|(_, parallel)| parallel)
            .then_some(scratch),
    );
    for i in 0..n_layers {
        let dense = load_dense_group(source, gpu, &layer_dense[i], &mut buf, room, &mut weights)?;
        let (expert_table, vram_o, map_o, p_up, p_dn) =
            if let (Some(ut), Some(dt)) = (layer_up[i], layer_dn[i]) {
                #[cfg(feature = "matrix-trial")]
                let order = if let Some(it) = &mut prior {
                    let counts = it.next().context("missing expert layer")?;
                    let split = &plan.experts[i];
                    let v = split.vram_experts;
                    if plan.mapped_shadows
                        && v > 0
                        && plan.cache_slots[i] == v
                        && split.pageable_experts == 0
                    {
                        let stride = (ut.stored_bytes + dt.stored_bytes) as usize / n_exp;
                        Some((preload.order(counts, v, v * stride)?, &mut preload))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (tbl, vo, mo, pu, pd) = load_expert_pair(
                    source,
                    gpu,
                    ut,
                    dt,
                    #[cfg(feature = "matrix-trial")]
                    order,
                    plan.experts[i],
                    plan.cache_slots[i],
                    n_exp,
                    &mut buf,
                    room,
                    &mut weights,
                )?;
                (Some(tbl), vo, mo, pu, pd)
            } else {
                (None, Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
        layers.push(LayerWeights {
            dense,
            expert_table,
            _vram_owners: vram_o,
            _mapped_owners: map_o,
            pageable_up: p_up,
            pageable_down: p_dn,
        });
    }
    #[cfg(feature = "matrix-trial")]
    if let Some(it) = prior {
        ensure!(it.len() == 0);
        eprintln!("Nano preload {}", serde_json::to_string(&preload)?);
    }
    let mut embeddings = Vec::new();
    for t in embed {
        let bytes = t.stored_bytes;
        let live = room.check(gpu)?;
        let (owner, matrix) = HostWeights::embedding(source, t, &live, room.headroom, buf.len())?;
        let group = if t.name == "token_embd.weight" {
            &mut globals
        } else {
            &mut layers.last_mut().unwrap().dense
        };
        ensure!(group.insert(strip_key(&t.name), matrix).is_none());
        embeddings.push(owner);
        room.held += bytes;
        weights.mapped += bytes;
    }
    drop(buf);
    room.held -= tiers::TRANSFER;
    Ok(Loaded {
        embeddings,
        globals,
        layers,
        weights,
    })
}

pub(super) fn log_startup(
    start: Instant,
    ctx: usize,
    weights: tiers::Bytes,
    gpu_alloc: usize,
    plan: &ModelPlan,
    peaks: &Peaks,
) {
    eprintln!(
        "NemoChonk startup {}",
        json!({
            "load_s": start.elapsed().as_secs_f64(),
            "ctx": ctx,
            "weights": weights,
            "vram_experts": plan.vram_experts(),
            "mapped_embeddings":plan.mapped_embeddings,
            "mapped_shadows":plan.mapped_shadows,
            "shadow_bytes":plan.shadow_bytes,
            "cache_slots":plan.cache_slots.iter().sum::<usize>(),
            "gpu_allocated": gpu_alloc,
            "draft_gpu":plan.draft_gpu,
            "host_reserved": plan.host_required,
            "overhead": plan.overhead,
            "peaks": peaks,
            "audit": plan.audit["matches"],
        })
    );
}
