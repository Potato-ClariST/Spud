"""CPU-only replay of the staged Rust branches with a scratch-overwrite sentinel."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apply


# Use the actual layout(), project_group(), guards and model snippets. A generation
# number models the single pack workspace. Each projection checks both the source
# and the generation, including the normalised query on the sparse path.
MOCK = r'''
#![allow(dead_code)]
use std::{cell::Cell, collections::HashMap};
type Result<T> = std::result::Result<T, ()>;
#[derive(Clone, Copy)]
struct Span(u64);
impl From<Span> for u64 { fn from(s:Span)->u64 { s.0 } }
impl Span { fn size(self)->usize { 8 } }
struct Policy { prompt16: bool }
struct Gpu { policy: Policy, window: Option<()>, capture: bool, packed_iq: Vec<u64>,
             writes: Cell<usize>, active: Cell<u64>, calls: Cell<usize> }
impl Gpu { fn capturing(&self) -> bool {self.capture} }
#[derive(Clone, Copy)]
struct Matrix { k: usize, n: usize, kind: u32, src: Span }
impl Matrix {fn kind(self)->Result<u32>{Ok(self.kind)}}
mod linear {
    use super::*;
    const HALF_ROWS: usize = 128;
    #[derive(Clone, Copy)]
    pub struct Operand { k: usize, layout: u32, epoch: usize }
    // LAYOUT
    pub fn pack(g:&Gpu, m:Matrix, x:Span, _:Span, rows:usize)->Result<Operand>{
        assert_eq!(x.0, m.src.0);
        g.writes.set(g.writes.get()+1);
        g.active.set(x.0);
        Ok(Operand{k:m.k,layout:layout(g,m,rows)?,epoch:g.writes.get()})
    }
    pub fn project(g:&Gpu,m:Matrix,p:Operand,_:Span,rows:usize)->Result<()>{
        assert_eq!(g.active.get(),m.src.0);
        assert_eq!(p.epoch,g.writes.get());
        assert_eq!((p.k,p.layout),(m.k,layout(g,m,rows)?));
        g.calls.set(g.calls.get()+1);
        Ok(())
    }
    // GROUP
    // SHARED
}
struct Buffers { cur:Span, shortcut:Span, pack_work:Span, q:Span, k:Span, v:Span, norm:Span,
    idx_q:Span, idx_k:Span, idx_w:Span, moe_logits:Span, lat_in:Span,
    moe_ids:Span, moe_weights:Span, topk_err:Span }
struct Cache { pending:Span }
impl Cache {fn stage(&self,_:&Gpu,_:Span,_:Span,_:usize)->Result<()>{Ok(())}}
struct Rules { indexer_top_k:usize }
fn run(rows:usize, pos:usize, mode:&str, enabled:bool) -> Result<()> {
    let g = &Gpu { policy:Policy{prompt16:mode!="mmq"}, window:(mode=="window").then_some(()),
        capture:mode=="capture", packed_iq:if mode=="iq" {vec![7]} else {vec![]},
        writes:Cell::new(0), active:Cell::new(0), calls:Cell::new(0) };
    let (verify,draft)=(mode=="verify",mode=="draft");
    let r=Rules{indexer_top_k:2048};
    let kv_c=Cache{pending:Span(if mode=="alias" {50} else {400})};
    let idx_c=Cache{pending:Span(416)};
    let a=Buffers{cur:Span(16), shortcut:Span(32), pack_work:Span(48), q:Span(64), k:Span(80),
        v:Span(96), norm:Span(112), idx_q:Span(128), idx_k:Span(144), idx_w:Span(160),
        moe_logits:Span(176), lat_in:Span(192), moe_ids:Span(208), moe_weights:Span(224),
        topk_err:Span(if mode=="alias" {45} else {240})};
    let m=|src,kind,n| Matrix{k:3072,n,kind,src};
    let mut w=HashMap::from([
        ("attn_q",m(a.cur,3,4096)), ("attn_k",m(a.cur,2,256)), ("attn_v",m(a.cur,2,256)),
        ("indexer.attn_k",m(a.cur,2,128)), ("indexer.proj",m(a.cur,0,4)),
        ("indexer.attn_q_b",m(a.norm,2,512)), ("ffn_gate_inp",m(a.shortcut,0,512)),
        ("ffn_latent_down",m(a.shortcut,3,768)) ]);
    if mode=="k" || mode=="layout" {
        for name in ["indexer.attn_k","ffn_latent_down"] {
            w.get_mut(name).unwrap().k=if mode=="k" {2816} else {3040};
        }
    }
    let plain=|m:Matrix,x:Span,out:Span|->Result<()>{
        let p=linear::pack(g,m,x,a.pack_work,rows)?;
        linear::project(g,m,p,out,rows)
    };
    let project_group=|parts:&[(Matrix,Span)],x:Span|linear::project_group(g,parts,x,a.pack_work,rows);
    // SETUP
    // SHARED_QKV
    let sparse=pos+rows>r.indexer_top_k;
    if sparse {
        // SHARED_INDEX
    }
    // SHARED_ROUTER
    // SHARED_LATENT
    let saved=if enabled && mode=="normal" && rows>=128 {2+usize::from(sparse)} else {0};
    // This mock counts every pack() call, including a short-mode FLOAT view.
    let extra=usize::from(rows<128 || mode=="mmq");
    let expected=4+2*usize::from(sparse)+extra;
    assert_eq!(g.writes.get(),expected-saved,"{rows} {mode}, pos={pos}");
    assert_eq!(g.calls.get(),6+2*usize::from(sparse));
    Ok(())
}
fn main(){
    let enabled=std::env::args().nth(1).unwrap()=="on";
    for mode in ["normal","verify","draft","capture","window","iq","mmq","alias","k","layout"] {
        for (rows,pos) in [(1,0),(127,2048),(128,1920),(128,1921),(2048,0),(8192,0),(8192,65536)] {
            run(rows,pos,mode,enabled).unwrap();
        }
    }
}
'''


def harness():
    src = (apply.ROOT / "crates/spud" / apply.LINEAR).read_text(encoding="utf-8")
    code = MOCK.replace("// LAYOUT", src[src.index("const FLOAT:"):src.index("pub fn compatible(")])
    code = code.replace("// GROUP", src[src.index("pub fn project_group("):src.index("/// Prompt tiles of")])
    for name in ("SHARED_QKV", "SHARED_INDEX", "SHARED_ROUTER", "SHARED_LATENT", "SHARED", "SETUP"):
        code = code.replace("// " + name, getattr(apply, name))
    return code


class Reuse(unittest.TestCase):
    def test_cpu_order_and_fallback(self):
        out = apply.ROOT / "target/agent-dispatch/shared"
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as temp:
            src = Path(temp) / "reuse.rs"
            src.write_text(harness(), encoding="utf-8")
            exe = Path(temp) / ("reuse.exe" if os.name == "nt" else "reuse")
            subprocess.run(["rustc", "--edition=2024", src, "-o", exe], check=True)
            for value in (None, "0", "1", "true", "01"):
                with self.subTest(value=value):
                    env = os.environ.copy()
                    env.pop("SPUD_SHARED_REUSE", None)
                    if value is not None:
                        env["SPUD_SHARED_REUSE"] = value
                    p = subprocess.run([exe, "on" if value == "1" else "off"],
                                       text=True, capture_output=True, env=env)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    labels = ['shared reused "' + key + '"' for key in
                              ("indexer.attn_k", "indexer.proj", "ffn_latent_down")]
                    self.assertCountEqual(p.stderr.splitlines(), labels if value == "1" else [])


if __name__ == "__main__":
    unittest.main()
