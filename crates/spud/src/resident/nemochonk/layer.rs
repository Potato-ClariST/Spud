//! Per-layer execution for NemoChonk (GDP / DSA Sparse Attention + HC + Dense/Latent MoE).
//! Single-stream NextN residuals follow llama.cpp PR #35028 (MIT).
use super::*;
use crate::ops::rope::{Qkv, Rope};
use spud_format::families::nemochonk::NemoChonkFfn;

impl Runtime {
    pub(super) fn run_layer(
        &mut self,
        i: usize,
        rows: usize,
        verify: bool,
        draft_offset: usize,
    ) -> Result<()> {
        let r = self
            .spec
            .nemochonk_rules
            .as_ref()
            .context("missing nemochonk rules")?;
        let h = self.spec.hidden_size;
        let layer_spec = r.layers[i];
        let g = &self.gpu;
        let w = &self.layers[i];
        let a = &self.work;
        let pos = self.position + draft_offset;
        let draft = i == self.trunk();

        let plain = |m: Matrix, x: Span, out: Span| -> Result<()> {
            let packed = linear::pack(g, m, x, a.pack_work, rows)?;
            linear::project(g, m, packed, out, rows)
        };

        let project_group = |parts: &[(Matrix, Span)], x: Span| -> Result<()> {
            linear::project_group(g, parts, x, a.pack_work, rows)
        };
        let prof = self.breakdown.enabled;
        let mark = |on: bool| on.then(Instant::now);
        // 1. Pre-sequence-mixer HC read + RMSNorm
        let t0 = mark(prof);
        if draft {
            // Single-stream shortcut reads the projected input before attention.
            self.draft_norm("ffn_pre_exp_norm", a.streams, a.shortcut, rows)?;
            self.draft_norm("attn_norm", a.streams, a.cur, rows)?;
        } else {
            hc::read_norm(
                g,
                a.streams,
                w["hc_attn_read"].data,
                Some(w["attn_norm"].data),
                a.cur,
                h,
                rows,
                r.rms_norm_eps,
            )?;
            #[cfg(feature = "dflash-eval")]
            if let Some(f) = &self.flash {
                f.capture(g, a.cur, i, rows)?;
            }
            // 2. Shortcut MoE read happens BEFORE sequence mixer write-back!
            if matches!(layer_spec.ffn, NemoChonkFfn::MoE { .. }) {
                hc::read_norm(
                    g,
                    a.streams,
                    w["hc_moe_read"].data,
                    Some(w["ffn_pre_exp_norm"].data),
                    a.shortcut,
                    h,
                    rows,
                    r.rms_norm_eps,
                )?;
            }
        }
        if let Some(t) = t0 {
            g.sync_compute()?;
            self.breakdown.hc_embed_head_s += t.elapsed().as_secs_f64();
        }
        // 3. Sequence mixer: GDP or DSA Sparse Attention
        let t_mix = mark(prof);
        if layer_spec.is_gdp {
            let gdp_idx = self.gdp_map[i];
            let st = self.gdp_states[gdp_idx];
            let sh = r.ssm_heads;
            let buf = gdp::Buffers {
                q_conv: a.q_conv,
                k_conv: a.k_conv,
                v_conv: a.v_conv,
                g: a.g,
                beta: a.beta,
                raw_out: a.gdp_out,
            };
            project_group(
                &[
                    (w["attn_q"], a.q),
                    (w["attn_k"], a.k),
                    (w["attn_v"], a.v),
                    (w["attn_gate"], a.gate),
                    (w["ssm_alpha"], a.alpha),
                    (w["ssm_beta"], a.beta),
                ],
                a.cur,
            )?;
            gdp::conv_prep(g, a.q, a.k, a.v, st, w["ssm_conv1d"].data, &buf, sh, rows)?;
            gdp::gates(
                g,
                a.alpha,
                w["ssm_dt.bias"].data,
                w["ssm_a"].data,
                a.beta,
                a.g,
                a.beta,
                sh,
                rows,
                r.ssm_decay_min,
            )?;
            gdp::scan(g, st, &buf, sh, rows)?;
            gdp::out_norm(
                g,
                a.gdp_out,
                a.gate,
                w["ssm_norm"].data,
                a.q,
                sh,
                rows,
                r.rms_norm_eps,
            )?;
            plain(w["attn_output"], a.q, a.norm)?;
        } else {
            let attn_idx = self.attn_map[i];
            let kv_c = self.kv_caches[attn_idx];
            let idx_c = self.idx_caches[attn_idx];
            let heads = self.spec.attention.query_heads;
            let kv_h = self.spec.attention.kv_heads;
            let scale = 1.0f32 / (self.spec.attention.head_dim as f32).sqrt();
            project_group(
                &[(w["attn_q"], a.q), (w["attn_k"], a.k), (w["attn_v"], a.v)],
                a.cur,
            )?;
            // DSA uses the projected keys directly. Keep both its dense
            // prefix and indexed tail on the same unrotated KV staging path.
            let layer_geom = spud_format::TransformerLayer {
                heads,
                kv: kv_h,
                dim: self.spec.attention.head_dim,
                rotary: 0,
                base: 10000.0,
                scale,
                frequencies: false,
                tied_kv: false,
            };
            Rope::unrotated(layer_geom, None).stage(
                g,
                Qkv {
                    data: [a.q, a.k, a.v],
                    gains: [None; 2],
                    value_norm: None,
                },
                kv_c,
                pos,
                rows,
                verify,
            )?;
            // Stage Lightning Indexer K cache.
            plain(w["indexer.attn_k"], a.cur, a.idx_k)?;
            let ln = norm::Norm {
                eps: r.layer_norm_eps,
                offset: 0.0,
                layer: true,
            };
            ln.apply_bias(
                g,
                r.indexer_dim,
                rows,
                a.idx_k,
                Some(w["indexer.k_norm"].data),
                Some(w["indexer.k_norm.bias"].data),
                a.idx_k,
            )?;
            idx_c.stage(g, a.idx_k, rows)?;

            let total_len = pos + rows;
            if total_len <= r.indexer_top_k {
                attn::Attention {
                    layer: layer_geom,
                    cap: 0.0,
                    cache: kv_c,
                    first: pos,
                    rows,
                }
                .run_mode(g, a.q, None, a.attn_partial, a.k, verify)?;
            } else {
                // Compute indexer queries & weights, then run in SCORE_BATCH row slices.
                ln.apply_bias(
                    g,
                    h,
                    rows,
                    a.cur,
                    Some(w["indexer.q_norm"].data),
                    Some(w["indexer.q_norm.bias"].data),
                    a.norm,
                )?;
                plain(w["indexer.attn_q_b"], a.norm, a.idx_q)?;
                plain(w["indexer.proj"], a.cur, a.idx_w)?;

                let mut row_off = 0usize;
                while row_off < rows {
                    let b = (rows - row_off).min(plan::nemochonk::SCORE_BATCH);
                    sparse::score(
                        g, a.idx_q, a.idx_w, idx_c, a.scores, pos, row_off, b, total_len,
                    )?;
                    sparse::topk(
                        g,
                        a.scores,
                        a.topk_ids,
                        a.topk_err,
                        total_len,
                        r.indexer_top_k,
                        pos,
                        row_off,
                        b,
                        // Attention overwrites its partial sums next.
                        Some(a.attn_partial),
                    )?;
                    let q_slice = a.q.floats(row_off * heads * 256, b * heads * 256);
                    let o_slice = a.k.floats(row_off * heads * 256, b * heads * 256);
                    sparse::attend(
                        g,
                        q_slice,
                        kv_c,
                        a.topk_ids,
                        a.attn_partial,
                        o_slice,
                        pos,
                        r.indexer_top_k,
                        b,
                        heads,
                        kv_h,
                        scale,
                        verify,
                    )?;
                    row_off += b;
                }
            }
            plain(w["attn_output"], a.k, a.norm)?;
        }
        if let Some(t) = t_mix {
            g.sync_compute()?;
            let dt = t.elapsed().as_secs_f64();
            if layer_spec.is_gdp {
                self.breakdown.gdp_s += dt;
            } else {
                self.breakdown.sparse_attn_s += dt;
            }
        }

        // 4. HC write-back after sequence mixer
        if draft {
            act::apply(g, a.streams, h * rows, act::Op::Add(a.norm))?;
        } else {
            hc::write(
                g,
                a.streams,
                w["hc_attn_mix"].data,
                w["hc_attn_write"].data,
                a.norm,
                h,
                rows,
            )?;
        }
        // 5. Optional FFN (Dense or Latent MoE)
        match layer_spec.ffn {
            NemoChonkFfn::None => {}
            NemoChonkFfn::Dense { intermediate } => {
                hc::read_norm(
                    g,
                    a.streams,
                    w["hc_ffn_read"].data,
                    Some(w["ffn_norm"].data),
                    a.cur,
                    h,
                    rows,
                    r.rms_norm_eps,
                )?;
                plain(w["ffn_up"], a.cur, a.shared_up)?;
                act::apply(
                    g,
                    a.shared_up,
                    rows * intermediate,
                    act::Op::Relu2TanhClamp(r.relu_tanh_clamp),
                )?;
                plain(w["ffn_down"], a.shared_up, a.norm)?;
                hc::write(
                    g,
                    a.streams,
                    w["hc_ffn_mix"].data,
                    w["hc_ffn_write"].data,
                    a.norm,
                    h,
                    rows,
                )?;
            }
            NemoChonkFfn::MoE { intermediate } => {
                if draft {
                    self.draft_norm("ffn_norm", a.streams, a.cur, rows)?;
                } else {
                    hc::read_norm(
                        g,
                        a.streams,
                        w["hc_ffn_read"].data,
                        Some(w["ffn_norm"].data),
                        a.cur,
                        h,
                        rows,
                        r.rms_norm_eps,
                    )?;
                }
                // Router logits & biased top-k on shortcut
                let t_moe = mark(prof);
                plain(w["ffn_gate_inp"], a.shortcut, a.moe_logits)?;
                let rc = moe_nc::RouteConfig {
                    experts: self.spec.num_experts(),
                    top: self.spec.top_k(),
                    scale: r.expert_weights_scale,
                    sigmoid: true,
                    norm: r.expert_weights_norm,
                    bias_on_logits: r.router_bias_on_logits,
                };
                let table = w.expert_table.as_ref().unwrap();
                let recorded = (rows == 1 || verify) && table.direct();
                let count = rows * rc.top;
                rc.route(
                    g,
                    a.moe_logits,
                    Some(w["exp_probs_b.bias"].data),
                    rows,
                    a.moe_ids,
                    a.moe_weights,
                    recorded.then(|| a.topk_err.floats(1 + rows + i * count, count)),
                )?;
                #[cfg(feature = "matrix-trial")]
                if recorded && let Some(loan) = table.pairs() {
                    loan.route(
                        g,
                        [table.up_ptrs, table.down_ptrs],
                        a.topk_err.floats(1 + rows + i * count, count),
                        a.moe_slots,
                        verify,
                    )?;
                }
                // Latent down projection
                plain(w["ffn_latent_down"], a.shortcut, a.lat_in)?;
                let ex = moe_nc::Executor {
                    mapped: &w._mapped_owners,
                    table,
                    pageable_up: &w.pageable_up,
                    pageable_down: &w.pageable_down,
                    lat: r.moe_latent_size,
                    inter: intermediate,
                    top: self.spec.top_k(),
                    clamp: r.relu_tanh_clamp,
                };
                let mwork = moe_nc::Work {
                    recorded,
                    verify,
                    mailbox: &self.mailbox,
                    ids: a.moe_ids,
                    weights: a.moe_weights,
                    x_q8: a.moe_xq8,
                    inter_q8: a.moe_inter,
                    branches: a.moe_branches,
                    slots: a.moe_slots,
                };
                ex.prefill_grouped(
                    g,
                    a.lat_in,
                    a.lat_out,
                    rows,
                    &mwork,
                    self.stage.as_mut(),
                    &mut self.traffic,
                )?;
                // RMSNorm routed latent output
                if let Some(t) = t_moe {
                    g.sync_compute()?;
                    self.breakdown.moe_s += t.elapsed().as_secs_f64();
                }
                let t_sh = mark(prof);
                norm::Norm {
                    eps: r.rms_norm_eps,
                    offset: 0.0,
                    layer: false,
                }
                .apply(
                    g,
                    r.moe_latent_size,
                    rows,
                    a.lat_out,
                    Some(w["ffn_routed_norm"].data),
                    None,
                    a.lat_out,
                )?;
                // Shared expert
                plain(w["ffn_up_shexp"], a.cur, a.shared_up)?;
                act::apply(
                    g,
                    a.shared_up,
                    rows * intermediate,
                    act::Op::Relu2TanhClamp(r.relu_tanh_clamp),
                )?;
                plain(w["ffn_down_shexp"], a.shared_up, a.norm)?;
                // Combine shared (a.norm) + latent_up (a.shortcut)
                plain(w["ffn_latent_up"], a.lat_out, a.shortcut)?;
                act::apply(g, a.norm, rows * h, act::Op::Add(a.shortcut))?;
                if let Some(t) = t_sh {
                    g.sync_compute()?;
                    self.breakdown.shared_dense_s += t.elapsed().as_secs_f64();
                }
                if draft {
                    act::apply(g, a.streams, h * rows, act::Op::Add(a.norm))?;
                } else {
                    hc::write(
                        g,
                        a.streams,
                        w["hc_ffn_mix"].data,
                        w["hc_ffn_write"].data,
                        a.norm,
                        h,
                        rows,
                    )?;
                }
            }
        }
        Ok(())
    }
}
