//! Execute a single dense transformer layer for prefill, verification or decode.
use super::*;

impl Runtime {
    pub(super) fn layer(&self, i: usize, rows: usize, verify: bool) -> Result<()> {
        let g = &self.gpu;
        let a = &self.work;
        let w = &self.layers[i];
        w.stage(self.uploads.as_ref())?;
        let r = self.spec.dense_rules.as_ref().unwrap();
        let graph = &r.graph;
        let l = graph.layers[i];
        let h = self.spec.hidden_size;
        let pos = self.position;
        let (c, suffix) = self.cache.layer(i);
        let pre = Norm {
            eps: r.rms_norm_eps,
            offset: r.norm_offset,
            layer: false,
        };
        let post = Norm {
            eps: r.post_norm_eps,
            ..pre
        };
        let residual = |key: &str| post.apply(g, h, rows, a.tmp, Some(w[key].data), Some(a.x), a.x);
        let q = w["attn_q"];
        let k = w["attn_k"];
        let v = if l.tied_kv { k } else { w["attn_v"] };
        let gate = self.spec.attention.gated_query;
        let plain = |m: Matrix, out: Span| -> Result<()> {
            let x = linear::pack(g, m, a.norm, a.partial, rows)?;
            linear::project(g, m, x, out, rows)
        };
        let dual = !linear::compatible(g, q, v, rows)?;
        if linear::fusable(g, q, rows)?
            && linear::compatible(g, q, k, rows)?
            && (!gate || linear::compatible(g, q, w["attn_gate"], rows)?)
            && (!dual || linear::second_plane(g, v, rows)?)
        {
            let (x, other) = pre.pack(
                g,
                q,
                dual.then_some((v, a.gate)),
                rows,
                a.x,
                w["attn_norm"].data,
                a.partial,
            )?;
            #[cfg(feature = "matrix-trial")]
            let combined = if !dual && !l.tied_kv {
                linear::bundle(
                    g,
                    x,
                    [(q, a.q), (k, a.k), (v, a.v)],
                    gate.then(|| (w["attn_gate"], a.gate)),
                )?
            } else {
                0
            };
            #[cfg(not(feature = "matrix-trial"))]
            let combined = 0;
            if combined == 0 {
                linear::project(g, q, x, a.q, rows)?;
                linear::project(g, k, x, a.k, rows)?;
                if !l.tied_kv {
                    linear::project(g, v, other, a.v, rows)?;
                }
            }
            if gate && combined < 4 {
                linear::project(g, w["attn_gate"], x, a.gate, rows)?;
            }
        } else {
            pre.apply(g, h, rows, a.x, Some(w["attn_norm"].data), None, a.norm)?;
            plain(q, a.q)?;
            plain(k, a.k)?;
            if !l.tied_kv {
                plain(v, a.v)?;
            }
            if gate {
                plain(w["attn_gate"], a.gate)?;
            }
        }
        if l.tied_kv {
            let n = rows * l.kv * l.dim;
            a.v.floats(0, n).copy_from(a.k.floats(0, n))?;
        }
        let rope = Rope {
            norm: r.qk_norm.then_some(pre),
            table: self.angles(i, rows),
            ..self.rope(i)
        };
        rope.stage(
            g,
            crate::ops::rope::Qkv {
                data: [a.q, a.k, a.v],
                gains: [w.optional("attn_q_norm"), w.optional("attn_k_norm")],
                value_norm: graph.normalize_values.then_some(pre),
            },
            c,
            pos,
            rows,
            verify,
        )?;
        let out = w["attn_output"];
        let packed = Attention {
            layer: l,
            cap: 0.,
            cache: c,
            first: pos,
            rows,
        }
        .pack_output(
            g,
            a.q,
            gate.then_some(a.gate),
            a.partial,
            a.up,
            verify,
            suffix,
            out,
        )?;
        linear::project(g, out, packed, a.tmp, rows)?;
        let (gate, up, down) = (w["ffn_gate"], w["ffn_up"], w["ffn_down"]);
        let mut paired = false;
        #[cfg(feature = "matrix-trial")]
        let mut packed = None;
        #[cfg(not(feature = "matrix-trial"))]
        let packed: Option<linear::Operand> = None;
        if linear::fusable(g, gate, rows)? && linear::compatible(g, gate, up, rows)? {
            ensure!(gate.k == h);
            let x = pre.residual_pack(
                g,
                post,
                verify,
                gate,
                rows,
                a.tmp,
                a.x,
                w["post_attention_norm"].data,
                w["ffn_norm"].data,
                a.partial,
            )?;
            #[cfg(feature = "matrix-trial")]
            if !verify && !graph.gelu {
                packed = linear::gated16(g, [gate, up, down], x, a.gate)?;
            }
            paired = packed.is_none() && !graph.gelu && linear::pair(g, gate, up, x, a.gate)?;
            if !paired && packed.is_none() {
                linear::project(g, gate, x, a.gate, rows)?;
                linear::project(g, up, x, a.up, rows)?;
            }
        } else {
            residual("post_attention_norm")?;
            pre.apply(g, h, rows, a.x, Some(w["ffn_norm"].data), None, a.norm)?;
            plain(gate, a.gate)?;
            plain(up, a.up)?;
        }
        let x = if let Some(x) = packed {
            x
        } else if paired {
            linear::pack(g, down, a.gate, a.partial, rows)?
        } else {
            act::pack(g, down, rows, a.gate, a.up, a.partial, graph.gelu)?
        };
        linear::project(g, down, x, a.tmp, rows)?;
        residual("post_ffw_norm")?;
        if graph.layer_scale {
            act::apply(
                g,
                a.x,
                h * rows,
                Op::Scale(1., Some(w["layer_output_scale"].data)),
            )?;
        }
        Ok(())
    }
}
