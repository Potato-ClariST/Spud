"""Stage prompt operand reuse in a disposable Spud source tree. No HIP changes."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LINEAR = "src/ops/linear.rs"
LAYER = "src/resident/nemochonk/layer.rs"

# A pack can only survive a group whose intervening writes avoid x, work and
# every output. The caller owns the scope and supplies every intervening write.
SHARED = "\n\n" + (ROOT / "crates/spud/kernels/shared/half/operand.rs").read_text(encoding="utf-8")

SETUP = r'''        let reuse = !verify && !draft && linear::share_enabled(g, rows);
        macro_rules! reused {
            ($name:literal) => {{
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("shared reused {:?}", $name));
            }};
        }
'''

QKV = '''            project_group(
                &[(w["attn_q"], a.q), (w["attn_k"], a.k), (w["attn_v"], a.v)],
                a.cur,
            )?;
            // Stage Q8/Q8 KV cache.
            kv_c.stage(g, a.k, a.v, rows)?;
            // Stage Lightning Indexer K cache.
            plain(w["indexer.attn_k"], a.cur, a.idx_k)?;'''

SHARED_QKV = '''            let qkv = [(w["attn_q"], a.q), (w["attn_k"], a.k), (w["attn_v"], a.v)];
            let sparse_rows = pos + rows > r.indexer_top_k;
            let operand = if reuse {
                // K/V staging, indexer staging and the Q normalisation use
                // independent buffers. Never give the Q projection this pack.
                let key = (w["indexer.attn_k"], a.idx_k);
                let idx = if sparse_rows { (w["indexer.proj"], a.idx_w) } else { key };
                linear::shared_prompt(
                    g,
                    rows,
                    [a.cur, a.pack_work],
                    &[qkv[0], qkv[1], qkv[2], key, idx][..4 + usize::from(sparse_rows)],
                    &[kv_c.pending, idx_c.pending, a.norm, a.idx_q],
                )?
            } else {
                None
            };
            if let Some(p) = operand {
                for (m, out) in qkv {
                    linear::project(g, m, p, out, rows)?;
                }
            } else {
                project_group(&qkv, a.cur)?;
            }
            kv_c.stage(g, a.k, a.v, rows)?;
            if let Some(p) = operand {
                linear::project(g, w["indexer.attn_k"], p, a.idx_k, rows)?;
                reused!("indexer.attn_k");
            } else {
                plain(w["indexer.attn_k"], a.cur, a.idx_k)?;
            }'''

INDEX = '''                plain(w["indexer.attn_q_b"], a.norm, a.idx_q)?;
                plain(w["indexer.proj"], a.cur, a.idx_w)?;'''

SHARED_INDEX = '''                if let Some(p) = operand {
                    // The only reordering: consume cur before norm reuses
                    // pack_work. These two independent results meet in score.
                    linear::project(g, w["indexer.proj"], p, a.idx_w, rows)?;
                    reused!("indexer.proj");
                    plain(w["indexer.attn_q_b"], a.norm, a.idx_q)?;
                } else {
                    plain(w["indexer.attn_q_b"], a.norm, a.idx_q)?;
                    plain(w["indexer.proj"], a.cur, a.idx_w)?;
                }'''

ROUTER = '''                plain(w["ffn_gate_inp"], a.shortcut, a.moe_logits)?;'''
SHARED_ROUTER = '''                let operand = if reuse {
                    linear::shared_prompt(
                        g,
                        rows,
                        [a.shortcut, a.pack_work],
                        &[(w["ffn_gate_inp"], a.moe_logits), (w["ffn_latent_down"], a.lat_in)],
                        &[a.moe_ids, a.moe_weights, a.topk_err],
                    )?
                } else {
                    None
                };
                if let Some(p) = operand {
                    linear::project(g, w["ffn_gate_inp"], p, a.moe_logits, rows)?;
                } else {
                    plain(w["ffn_gate_inp"], a.shortcut, a.moe_logits)?;
                }'''

LATENT = '''                plain(w["ffn_latent_down"], a.shortcut, a.lat_in)?;'''
SHARED_LATENT = '''                if let Some(p) = operand {
                    linear::project(g, w["ffn_latent_down"], p, a.lat_in, rows)?;
                    reused!("ffn_latent_down");
                } else {
                    plain(w["ffn_latent_down"], a.shortcut, a.lat_in)?;
                }'''


def stage(base: Path) -> dict[str, str]:
    """Patch only two isolated Rust files and return their relative paths and SHA256."""
    base = base.resolve(strict=True)
    rel = base.relative_to(ROOT / "target").parts
    if not ((len(rel) == 3 and rel[0].startswith("lab-shared-"))
            or rel[:-2] == ("agent-dispatch", "shared")) or rel[-2:] != ("crates", "spud"):
        raise ValueError(f"expected an isolated shared trial, got {base}")
    texts = {}
    for name in (LINEAR, LAYER):
        path = base / name
        if path.resolve(strict=True) != path or path.stat().st_nlink != 1:
            raise ValueError(f"refusing to edit linked file {path}")
        texts[name] = path.read_text(encoding="utf-8")
    if "pub fn shared_prompt(" in texts[LINEAR]:
        raise ValueError("already staged")
    texts[LINEAR] += SHARED
    prof = "        let prof = self.breakdown.enabled;"
    for old, new in ((prof, SETUP + prof), (QKV, SHARED_QKV), (INDEX, SHARED_INDEX),
                     (ROUTER, SHARED_ROUTER), (LATENT, SHARED_LATENT)):
        if texts[LAYER].count(old) != 1:
            raise ValueError(f"review {LAYER} before staging operand reuse: {old}")
        texts[LAYER] = texts[LAYER].replace(old, new)
    for name, text in texts.items():
        (base / name).write_text(text, encoding="utf-8", newline="\n")
    return {name: sha256(text.encode("utf-8")).hexdigest() for name, text in texts.items()}
