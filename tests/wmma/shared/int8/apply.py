"""Add only the isolated opt-in call site. The owner registers the module and flag."""
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[4]/"crates/spud"


def once(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f"staged source changed near {old[:72]!r}")
    return text.replace(old,new,1)


def stage(base: Path):
    """Apply to a staged crates/spud or its parent workspace, never the live tree."""
    base=Path(base).resolve()
    if (base/"crates/spud/src/resident").is_dir():
        base=(base/"crates/spud").resolve()
    if base==SOURCE or not (base/"src/resident").is_dir():
        raise ValueError("use an isolated copy of crates/spud")
    root=base/"src/resident"
    quant=root/"weights/quant"
    graph=root/"dflash/graph.rs"
    linear=root/"dflash/linear.rs"
    shared=quant/"shared_prompt.rs"
    dest=quant/"paired.rs"
    if dest.exists():
        raise ValueError("paired helper already present")
    paths=(graph,linear,shared,dest)
    if any(not p.resolve().is_relative_to(base) or p.resolve().is_relative_to(SOURCE) for p in paths):
        raise ValueError("staged path resolves outside the isolated crate")
    graph_src=graph.read_text(encoding="utf8")
    linear_src=linear.read_text(encoding="utf8")
    shared_src=shared.read_text(encoding="utf8")
    helper=(SOURCE/"kernels/shared/int8/paired.rs").read_text(encoding="utf8")
    graph_src=once(graph_src,'''        let &Pass { g, n, .. } = pass;
        self.k.pair(&self.v, pass, x, [k, v])?;
''','''        self.k.pair(&self.v, pass, x, [k, v])?;
        self.rotate_keys(pass, k, pos)
    }

    fn rotate_keys(&self, pass: &Pass, k: Span, pos: usize) -> Result<()> {
        let &Pass { g, n, .. } = pass;
''')
    graph_src=once(graph_src,'''        for (i, layer) in self.layers.iter().enumerate() {
            layer.kv(pass, x, [k, v], pos)?;
            launch!(g, c"dflash_commit", n, 256, k, v, self.ring(i), pos as u32);
        }
        Ok(())
''','''        crate::resident::weights::Matrix::project_paired_rows(
            g,
            x,
            n,
            pass.pack,
            [k, v],
            self.layers.each_ref().map(|l| [l.k.quantized(), l.v.quantized()]),
            self.cache,
            self.layers.each_ref().map(|l| l.k_norm),
            |i| self.layers[i].k.pair(&self.layers[i].v, pass, x, [k, v]),
            |i| {
                self.layers[i].rotate_keys(pass, k, pos)?;
                launch!(g, c"dflash_commit", n, 256, k, v, self.ring(i), pos as u32);
                Ok(())
            },
        )
''')
    linear_src=once(linear_src,"impl Weight {\n",'''impl Weight {
    pub(super) fn quantized(&self) -> Option<&Matrix> {
        self.quant.as_ref()
    }

''')
    if "fn disjoint(" not in shared_src or 'include!("paired.rs")' in shared_src:
        raise ValueError("review shared prompt validator")
    shared_src+='\n#[cfg(feature = "dflash-eval")]\ninclude!("paired.rs");\n'
    # Replace staged copies atomically, preserving any source hardlinks.
    for path,text in zip(paths,(graph_src,linear_src,shared_src,helper),strict=True):
        tmp=path.with_suffix(".pair-stage.tmp")
        with tmp.open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
        tmp.replace(path)
    return paths
