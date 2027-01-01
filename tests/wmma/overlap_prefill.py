"""Separate trial for early input ordering, deferred FP16 and layer selection."""
import argparse
import difflib
import json
from pathlib import Path
import subprocess

from shared_prefill import shared, LAB, sha


def stage_overlap(dst):
    shared(dst)
    patch=LAB/"overlap.patch"
    args=["git","apply","--directory="+dst.as_posix(),str(patch)]
    subprocess.run(args[:2]+["--check"]+args[2:],check=True)
    subprocess.run(args,check=True)
    record=dst/"experiment.patch"
    delta=[record.read_text(encoding="utf8"),patch.read_text(encoding="utf8")]
    src=dst/"crates/spud/src/resident"

    def edit(name,changes):
        path=src/name
        before=value=path.read_text(encoding="utf8")
        for a,b in changes:
            if value.count(a)!=1:
                raise ValueError("check edit in "+name+" at "+a)
            value=value.replace(a,b)
        path.write_text(value,encoding="utf8")
        delta.extend(difflib.unified_diff(before.splitlines(True),value.splitlines(True),
                                         "shared/"+name,"overlap/"+name))

    header=(LAB/"iq_next.hpp").read_text(encoding="utf8")
    edit("../../prefill_trial.hpp",[("#undef EXPERT","#undef EXPERT\n"+header)])
    edit("weights.rs",[("pub struct Layer {","""pub struct Layer {
    #[cfg(feature = "wmma-trial")]
    pub(in crate::resident) trial_layer: Option<usize>,""")])
    edit("weights/load.rs",[(".map(|_| Layer::default())",""".map(|_idx| Layer {
                    #[cfg(feature = "wmma-trial")]
                    trial_layer: Some(_idx as usize),
                    ..Layer::default()
                })""")])
    edit("prompt.rs",[
        ("input: Span, pos: u32, first: usize,","input: Span, mix: Span, pos: u32, first: usize,"),
        ("        read(input)?;",'''        ensure!(mix.size() == n*64);
        let mut ranks=vec![0u8; mix.size()];
        mix.read(&mut ranks)?;
        std::fs::File::create_new(dir.join(format!("prefill-{n}-{sequence}.mix")))?.write_all(&ranks)?;
        read(input)?;'''),
    ])
    first="plan.capture(g, l, self.input.floats(0, n * 2048), "
    edit("reuse.rs",[(first,first+"mix, ")])
    edit("weights/quant/prefill_trial.rs",[
        ("    header3: bool,", "    header3: bool,\n    schedule: usize,"),
        ("            header3: std::env::var",'''            schedule: int("SPUD_I8_SCHEDULE",0),
            header3: std::env::var'''),
        ("        IQ3_XXS if opt.iq3 && opt.header3",'''        IQ3_XXS if opt.iq3 && opt.schedule==1 => Some((1,c"iq_wide_10")),
        IQ3_S if opt.iq3 && opt.schedule==1 => Some((2,c"iq_wide_12")),
        IQ3_XXS if opt.iq3 && opt.schedule==2 => Some((1,c"iq_lut_10")),
        IQ3_S if opt.iq3 && opt.schedule==2 => Some((2,c"iq_lut_12")),
        IQ3_XXS if opt.iq3 && opt.header3'''),
        ("    early: bool,","    early: bool,\n    defer: bool,\n    from_layer: usize,"),
        ('            early: std::env::var("SPUD_I8_EARLY")', '''            from_layer: int("SPUD_I8_FROM_LAYER",0),
            defer: std::env::var("SPUD_I8_DEFER").as_deref()==Ok("1"),
            early: std::env::var("SPUD_I8_EARLY")'''),
        ("pub(in crate::resident) fn early_pack(gpu:",'''pub(in crate::resident) fn use_layer(layer: Option<usize>, layout: ExpertLayout, tokens: usize) -> bool {
    let opt=options();
    reuse_pack() && layer.is_some_and(|i| i >= opt.from_layer)
        && (opt.min_tokens.max(128)..=opt.max_tokens.min(8192)).contains(&tokens)
        && layout.gate == layout.up && match layout.gate {
            IQ3_XXS | IQ3_S => opt.iq3, IQ4_XS => opt.iq4, _ => false,
        }
}

pub(in crate::resident) fn defer_half() -> bool { options().defer && reuse_pack() }

pub(in crate::resident) fn early_pack(gpu:'''),
    ])
    edit("weights/quant/mod.rs",[
        ("{early_order, early_pack, reuse_pack}", "{early_order, early_pack, defer_half, use_layer}"),
        ("pub fn pack_tokens(g: &Gpu,",'''#[cfg(feature = "wmma-trial")]
pub(in crate::resident) fn can_defer_half(g: &Gpu, layout: ExpertLayout, n: usize) -> bool {
    defer_half() && experts16(g, layout, n) && g.quant.is_some() && !g.capturing()
}

pub fn pack_tokens(g: &Gpu,'''),
    ])
    edit("moe/execute.rs",[
        (first,first+"mix_weights, "),
        ("            let independent = || -> Result<Option<Span>> {",'''            #[cfg(feature = "wmma-trial")]
            let use_trial = weights::quant::use_layer(l.trial_layer,layout,n);
            #[cfg(feature = "wmma-trial")]
            let defer_half = use_trial && weights::quant::can_defer_half(g,layout,n);
            let pack_routed = || -> Result<Option<Span>> {
                let area = self.work.part(0, n * 4096);
                #[cfg(feature = "wmma-trial")]
                if defer_half {
                    // Reserve the same FP16 range. A fallback initializes it before its first read.
                    return Ok(Some(area));
                }
                weights::quant::pack_tokens(g, layout, x, area)
            };
            let independent = || -> Result<Option<Span>> {'''),
        ("weights::quant::pack_tokens(g, layout, x, self.work.part(0, n * 4096))\n","pack_routed()\n"),
        ("weights::quant::pack_tokens(g, layout, x, self.work.part(0, n * 4096))?","pack_routed()?"),
        ("let share = half && weights::quant::reuse_pack();", """let share = half && use_trial;
            #[cfg(feature = "wmma-trial")]
            ensure!(!defer_half || share);
            #[cfg(feature = "wmma-trial")]
            let mut need_half = defer_half;"""),
        ("share.then_some((&mut cached_panel, None))","share.then_some((&mut cached_panel, None, &mut need_half))"),
        ("Some((&mut cached_panel, ordered))","Some((&mut cached_panel, ordered, &mut need_half))"),
    ])
    edit("weights/quant/prompt.rs",[
        ("cache: Option<(&mut Option<Span>, Option<prefill_trial::Ordered>)>,",
         "cache: Option<(&mut Option<Span>, Option<prefill_trial::Ordered>, &mut bool)>,"),
        ("        let trial = matches!(mode, Routes::Prepared(_))",'''        let (cache, need_half) = match cache {
            Some((v, ordered, pending)) => (Some((v, ordered)),Some(pending)),
            None => (None,None),
        };
        #[cfg(feature = "wmma-trial")]
        let trial = matches!(mode, Routes::Prepared(_))'''),
        ("        if ge == ue && !trial {", '''        #[cfg(feature = "wmma-trial")]
        if !trial && let Some(pending)=need_half && *pending {
            pack_pairs16(g, x, 2048, 2048, tokens, src)?;
            *pending=false;
        }
        if ge == ue && !trial {'''),
    ])
    record.write_text("".join(delta),encoding="utf8")
    manifest=dst/"experiment-sha.json"
    paths=set(json.loads(manifest.read_text()))
    paths.update(f.relative_to(dst).as_posix() for f in src.rglob("*.rs"))
    manifest.write_text(json.dumps({f:sha(dst/f) for f in sorted(paths)},indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dst",type=Path)
    stage_overlap(ap.parse_args().dst)
