"""CPU planning for native Q8_0 x D4 replay. No GPU imports or engine launch."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Layout:
    # Output rows and tokens covered by a block. A paired tile writes
    # 'rows' rows to EACH output buffer.
    rows: int
    tokens: int
    threads_x: int
    threads_y: int = 1
    dynamic_lds: int = 0

    def launch(self, n, rows):
        if min(n, rows) < 1:
            raise ValueError("empty launch")
        return ((rows+self.rows-1)//self.rows, (n+self.tokens-1)//self.tokens), (
            self.threads_x, self.threads_y), self.dynamic_lds


DOWN, UP, NORM, CODE = "hcxd_next", "hcx_cols", "norm_pack_prompt", "hc_code_prompt"
MMQ, TILE, LARGE = "mmq_q8", "mmq_tile_dense_q8_64", "mmq_dense_q8_128"
ROWS, REF = "pack_rows", "pack_reference"
LINKED = {"kernels": (NORM, CODE, ROWS, REF), "mmq": (MMQ, TILE, LARGE),
          "hcdown": (DOWN,), "pipeline": (UP,)}
ABI = {NORM:"pppppp444", CODE:"p4p4", ROWS:"pp444p44", REF:"pp44444p44"}
BASE = {DOWN:Layout(32,128,256), UP:Layout(16,128,256), MMQ:Layout(64,64,32,4,32768),
        TILE:Layout(64,64,32,4), LARGE:Layout(128,128,32,8,61440)}
DENSE = {f"si8d_{name}":Layout(r,t,2*t) for name,r,t in (
    ("panel",32,128), ("short",32,64), ("narrow",16,32), ("split",32,128),
    ("stripe",32,128), ("fold",32,128), ("wide",32,128), ("flat",32,128), ("dual",64,128))}
PAIR = {f"si8p_{name}":Layout(r,t,2*t) for name,r,t in (
    ("panel",16,128), ("short",16,64), ("tiny",16,32), ("fold",16,128), ("dual",32,128))}
MIX = {"si8u_"+name:Layout(16,t,2*t) for name,t in (
    ("cols",128), ("unroll",128), ("flat",128), ("early",128), ("mix",128),
    ("fold",128), ("all",128), ("split",128), ("double",256))}
LAYOUTS = BASE | DENSE | PAIR | MIX


def abi(name):
    if name in ABI:
        return ABI[name]
    if name == UP or name in MIX:
        return "pppppp4"
    if name in PAIR:
        return "ppppp4444"
    if name in LAYOUTS:
        return "ppp4444p"
    raise ValueError("unknown kernel "+name)


def geometry(name, k, rows, n):
    if min(k,n,rows) < 1 or k%256 or n > 8192:
        raise ValueError("invalid K, N or M")
    if name == NORM:
        return (4*n,1), (256,1), 0
    if name == CODE:
        return (n,1), (256,1), 0
    if name == ROWS:
        return (k//128,n), (128,1), 0
    if name == REF:
        return ((k*n+2047)//2048,1), (256,1), 0
    if name in MIX or name == UP:
        if (k,rows)!=(256,8192):
            raise ValueError("four-stream mix requires the original HC geometry")
        rows //= 4
    if name == DOWN and (k,rows)!=(8192,260):
        raise ValueError("P3 HC down geometry required")
    if name == LARGE and (rows%128 or n%128):
        raise ValueError("incomplete 128-token tile")
    if name == TILE and rows%128:
        raise ValueError("incompatible dense Q8 kernel")
    return LAYOUTS[name].launch(n,rows)


@dataclass(frozen=True)
class Shape:
    key: str
    model: str
    layer: int
    names: tuple
    k: int
    rows: int
    pack: str
    gain: str = ""
    down: str = ""

    @property
    def outputs(self):
        return 2048 if self.key == "up" else self.rows

    @property
    def group(self):
        return "mix" if self.key == "up" else "pair" if len(self.names)==2 else "dense"

    def reference(self,n,q8_only=False):
        if not 2<=n<=8192:
            raise ValueError("use prompt rows 2..8192, excluding single-token decode")
        if self.key in ("down","up"):
            if not 128<=n<=895:
                raise ValueError("use a P3 HC slice of 128..895 tokens")
            return (DOWN if self.key=="down" else UP), "P3 HC"
        if self.key.startswith("nano"):
            if n<8 or (n>=128 and not q8_only):
                raise ValueError("Nano D4 applies at 8..127 tokens with prompt16. Use --q8-only for forced Q8 at 128+")
            return (LARGE if n%128==0 else MMQ), ("forced D4, normal path FP16" if n>=128 else "Nano D4")
        if self.key.startswith("draft"):
            if n<=8:
                raise ValueError("draft proposal at <=8 uses MMVQ")
            return TILE, "Q8 DFlash context"
        if self.key=="shared_pair" and n>=128:
            if not q8_only:
                raise ValueError("shared Q8 weights normally use prompt16 here")
            return TILE, "forced D4, normal path FP16"
        return (TILE if self.rows%128==0 else MMQ), "Qwen4 D4"


def shape(key, model="v35-iq3s", layer=None, sub="attn"):
    if sub not in ("attn","ffn"):
        raise ValueError("unknown HC branch")
    if layer is None:
        layer = 3 if key.startswith("nano") else 0
    if layer < 0:
        raise ValueError("invalid layer")
    prefix=f"blk.{layer}."
    def wt(name):
        return prefix+name+".weight"
    if key in ("down","up"):
        hc="hc_"+sub+"_"
        down,up=wt(hc+"down_inject"),wt(hc+"up")
        name,k,rows=(down,8192,260) if key=="down" else (up,256,8192)
        return Shape(key,model,layer,(name,),k,rows,NORM,wt(hc+"norm"),down)
    if key.startswith("nano"):
        model="nano"
    if key.startswith("draft"):
        model="dflash-Qwen4-35B-A3B-Q8_0"
    specs = {
        "nano_down":(("ffn_latent_down",),3072,768,ROWS),
        "nano_up":(("ffn_latent_up",),768,3072,ROWS),
        "beta":(("ssm_beta_alpha",),2048,64,REF),
        "draft_kv":(("attn_k","attn_v"),2048,256,ROWS),
        "draft_ffn":(("ffn_gate","ffn_up"),2048,6144,ROWS),
        "shared_pair":(("ffn_gate_shexp","ffn_up_shexp"),2048,512,REF)}
    if key not in specs:
        raise ValueError("unknown case "+key)
    names,k,rows,pack=specs[key]
    return Shape(key,model,layer,tuple(map(wt,names)),k,rows,pack)


def index(root):
    assets={}
    for part in ("assets.json","unsloth/assets.json"):
        assets.update(json.loads((Path(root)/part).read_text(encoding="utf-8-sig")))
    return assets


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensors(asset, geom):
    path=Path(asset["path"])
    if path.stat().st_size!=asset["size"]:
        raise ValueError("model size changed "+str(path))
    spec={k:("Q8_0",[geom.k,geom.rows]) for k in geom.names}
    if geom.gain:
        spec.update({geom.gain:("F32",[8192]),geom.down:("Q8_0",[8192,260])})
    result={}
    with path.open("rb") as f:
        start=asset["data_start"]
        if digest(f.read(start))!=asset["header_sha256"]:
            raise ValueError("reindex model header "+str(path))
        for key,(enc,dims) in spec.items():
            kind,shape_,offset=asset["tensors"][key]
            if (enc,dims)!=(kind,shape_) or offset<0:
                raise ValueError(f"incompatible {key} {kind} {shape_}")
            f.seek(start+offset)
            if enc=="F32":
                a=np.fromfile(f,dtype="<f4",count=dims[0])
                if len(a)!=dims[0] or not np.isfinite(a).all():
                    raise ValueError("invalid norm gain")
            else:
                k,r=dims
                a=np.fromfile(f,dtype="u1",count=k//32*r*34).reshape(r,k//32,34)
                if not np.isfinite(a[:,:,:2].view("<f2")).all():
                    raise ValueError("non-finite Q8_0 scale")
            result[key]=a
    return result
