"""Extend an already staged iqfix experiment. Run from the repository root."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

LAB = Path("tests/wmma")
QUANT = "src/resident/weights/quant/"
GATES = {4: "Q4_K", 5: "Q5_K", 7: "IQ4_XS"}
DOWN = {4: "Q4_K", 5: "Q5_K", 6: "Q6_K", 7: "IQ4_XS", 12: "IQ3_S"}


def once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError("review iqfix insertion point " + marker[:100])
    return text.replace(marker, replacement, 1)


def controls(text):
    # Two existing IQ3 gate bits, three new gate bits, five independent down bits.
    # In particular, IQ3_S gate and IQ3_S down must never mask one another.
    fields, choices, gate, down, bits = [], [], [], [], []
    for is_down, encodings in ((False, GATES), (True, DOWN)):
        role = "down" if is_down else "gate"
        prefix = "extra_down_" if is_down else "extra_"
        for code, enc in encodings.items():
            key = role + str(code)
            fields.append(f"    {key}: Option<&'static CStr>,")
            choices.append(f'        {key}: pick("SPUD_FP16_{role.upper()}_{code}", '
                           f'c"{prefix}skip_{code}", c"{prefix}fast_{code}"),')
            (down if is_down else gate).append(f"        {enc} => choices().{key},")
            bits.append(f"        ({str(is_down).lower()}, {enc}) => 1 << {len(bits)+2},")
    text = once(text, "AtomicU8, Ordering", "AtomicU16, Ordering")
    text = once(text, "    trace: bool,", "\n".join(fields) + "\n    trace: bool,")
    text = once(text, "        trace: std::env::var_os", "\n".join(choices) + "\n        trace: std::env::var_os")
    before = "pub(super) fn choose("
    after = "    if choices().trace || SEEN.load"
    if text.count(before) != 1 or text.count(after) != 1:
        raise ValueError("review IQ3 dispatch and launch markers")
    return text[:text.index(before)] + r'''fn pick(key: &str, skip: &'static CStr, fast: &'static CStr) -> Option<&'static CStr> {
    match std::env::var(key).as_deref() {
        Ok("skip") => Some(skip),
        Ok("fast") => Some(fast),
        _ => None,
    }
}

fn payload(span: Span, bytes: usize, align: u64) -> bool {
    let ptr = u64::from(span);
    bytes != 0 && span.size() >= bytes && ptr != 0 && ptr.is_multiple_of(align)
        && ptr.checked_add(bytes as u64).is_some()
}

fn weights(span: Span, enc: Encoding) -> bool {
    let stride = expert_bytes(enc);
    payload(span, span.size(), 2) && span.size().is_multiple_of(stride)
        && (1..=256).contains(&(span.size() / stride))
}

fn separate(out: Span, bytes: usize, inputs: &[(Span, usize)]) -> bool {
    let dst = u64::from(out);
    inputs.iter().all(|&(src, len)| {
        let addr = u64::from(src);
        if addr < dst { dst - addr >= len as u64 } else { addr - dst >= bytes as u64 }
    })
}

// The HIP runtime already validates gfx1201 Wave32. Use the actual prompt
// tile height here, even when a late staged slab contains very few pairs.
fn eligible(g: &Gpu, n: usize, tokens: usize, tiles: Span) -> bool {
    let nt = tiles.size() / 12;
    (128..=8192).contains(&tokens) && n != 0 && n <= 8*tokens
        && n.div_ceil(64) <= nt && nt <= u32::MAX as usize
        && tiles.size().is_multiple_of(12) && payload(tiles,tiles.size(),4)
        && g.policy.prompt16 && !g.policy.split_mmq && !g.policy.indexed_mmq
        && g.expert_kernels(tokens).width <= 64 && !g.capturing()
}

pub(super) fn choose(
    g: &Gpu, enc: Encoding, n: usize, tokens: usize, tiles: Span, pairs: Span,
    [gate,up,x,dst]: [Span;4],
) -> Option<&'static CStr> {
    let kernel = match enc {
        IQ3_XXS => choices().xxs,
        IQ3_S => choices().s,
''' + "\n".join(gate) + r'''
        _ => None,
    }?;
    if !eligible(g,n,tokens,tiles) || !payload(pairs,n*4,4) {
        return None;
    }
    // The existing gate_up16 call site fixes the dimensions at 2048 x 512.
    (gate.size() == up.size() && weights(gate,enc) && weights(up,enc)
        && payload(x,tokens*4096,16) && payload(dst,n*1024,2)
        && separate(dst,n*1024,&[(gate,gate.size()),(up,up.size()),(x,tokens*4096),
            (tiles,tiles.size()),(pairs,n*4)]))
        .then_some(kernel)
}

pub(super) fn choose_down(
    g: &Gpu, enc: Encoding, n: usize, tokens: usize, tiles: Span, [w,q,y]: [Span;3],
) -> Option<&'static CStr> {
    let kernel = match enc {
''' + "\n".join(down) + r'''
        _ => None,
    }?;
    (eligible(g,n,tokens,tiles) && weights(w,enc) && payload(q,n*1024,16)
        && y.size() == n*4096 && payload(y,n*4096,2)
        && separate(y,n*4096,&[(w,w.size()),(q,n*1024),(tiles,tiles.size())]))
        .then_some(kernel)
}

pub(super) fn launched(enc: Encoding, kernel: &'static CStr, n: usize, tokens: usize, down: bool) {
    static SEEN: AtomicU16 = AtomicU16::new(0);
    let bit: u16 = match (down,enc) {
        (false, IQ3_XXS) => 1,
        (false, IQ3_S) => 2,
''' + "\n".join(bits) + r'''
        _ => return,
    };
''' + text[text.index(after):]


def dispatch(text):
    text = once(text, "iq3_fp16::choose(g, enc, n, tokens, tiles, pairs);",
                "iq3_fp16::choose(g, enc, n, tokens, tiles, pairs, [gate, up, x, dst]);")
    text = once(text, "iq3_fp16::launched(enc, selected, n, tokens);",
                "iq3_fp16::launched(enc, selected, n, tokens, false);")
    # Keep the ordinary expert16 API, including tests and separate gate/up projections.
    # Only the routed down call in prompt.rs supplies the original prompt height.
    start = "pub(super) fn expert16("
    end = ") -> Result<()> {\n    let [full, half, _] ="
    sig = text[text.index(start):text.index(end, text.index(start))]
    text = once(text, sig + end, sig + r''') -> Result<()> {
    expert16_for(g, enc, w, q, y, [k, r], (n, rows), (tiles, pairs), None)
}

#[allow(clippy::too_many_arguments)]
''' + sig.replace("fn expert16(", "fn expert16_for(") + r'''    _prompt_tokens: Option<usize>,
''' + end)
    marker = "    let kernel = if narrow { half } else { full };"
    text = once(text, marker, marker + r'''
    #[cfg(feature = "wmma-trial")]
    let active = _prompt_tokens.and_then(|tokens| {
        if !narrow || [k, r] != [512, 2048] || rows != n || pairs.is_some() {
            return None;
        }
        iq3_fp16::choose_down(g, enc, n, tokens, tiles, [w, q, y])
            .map(|selected| (selected, tokens))
    });
    #[cfg(feature = "wmma-trial")]
    let kernel = active.map_or(kernel, |(selected, _)| selected);''')
    return once(text, "    )\n}\n\nimpl Layer {\n    /// Router scores", r'''    )?;
    #[cfg(feature = "wmma-trial")]
    if let Some((selected, tokens)) = active {
        iq3_fp16::launched(enc, selected, n, tokens, true);
    }
    Ok(())
}

impl Layer {
    /// Router scores''')


def changes(base):
    def read(name):
        return (base / name).read_text(encoding="utf8")

    header = read("prefill_trial.hpp")
    if "namespace iq_half_fast {" not in header or "namespace fp_extra_down {" in header:
        raise ValueError("expected a fresh iqfix stage")
    # Append the unchanged L0 definitions after the FP16 helpers, without standalone includes.
    for name in ("fp_extra.hpp", "fp_down.hpp"):
        header += "\n" + (LAB / name).read_text(encoding="utf8") + "\n"
    prompt = read(QUANT + "prompt.rs")
    marker = '''        return expert16(
            g,
            de,
            weights[2],
            q,
            out,
            [512, 2048],
            (n, n),
            (tiles, None),
        );'''
    prompt = once(prompt, marker, marker.replace("expert16(", "expert16_for(").replace(
        "(tiles, None),", "(tiles, None),\n            Some(tokens),"))
    return {
        "prefill_trial.hpp": header,
        QUANT + "iq3_fp16.rs": controls(read(QUANT + "iq3_fp16.rs")),
        QUANT + "prompt16.rs": dispatch(read(QUANT + "prompt16.rs")),
        QUANT + "prompt.rs": prompt,
    }


def extend(dst):
    dst = Path(dst)
    if not dst.resolve().is_relative_to(Path("target").resolve()):
        raise ValueError("expected an isolated iqfix stage under target")
    record = dst / "experiment.patch"
    manifest = dst / "experiment-sha.json"
    paths = set(json.loads(manifest.read_text(encoding="utf8")))
    delta = [record.read_text(encoding="utf8")]
    base = dst / "crates/spud"
    updates = changes(base)
    for name, text in updates.items():
        file = base / name
        before = file.read_text(encoding="utf8")
        paths.add(file.relative_to(dst).as_posix())
        delta.extend(difflib.unified_diff(before.splitlines(True), text.splitlines(True),
                                         "iqfix/" + name, "extra/" + name))
        file.write_text(text, encoding="utf8")
    record.write_text("".join(delta), encoding="utf8")
    paths.add("experiment.patch")
    hashes = {k: hashlib.sha256((dst / k).read_bytes()).hexdigest() for k in sorted(paths)}
    manifest.write_text(json.dumps(hashes, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path)
    extend(parser.parse_args().dst)
