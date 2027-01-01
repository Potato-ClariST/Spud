"""Build-time only. Add selected code objects to a verified P3 copy under target/."""
import argparse
import difflib
import json
from pathlib import Path
import re
import shutil

from session import HERE, load, save, series, sha, write

SOURCE = Path("target/lab-pipeline-p3")
COMMON = Path("crates/spud/kernels/shared")
GPU = "src/resident/gpu/"
# Signature letters come from the project's own AMD metadata parser.
ABI = dict(Q5K="pppuuuu",Q8="pppuuuu",Iq3Xxs="pppuuuu",Iq3S="pppuuuu",NormHalf="pppuuuu",
           DenseKv="ppppuuuuuuuu",ListedKv="pppppuuuuuuu",SplitKv="pppppuuuuuuu",D4Pair="pppppuuuu",
           Pack="ppuuu",Pairs="ppuuu",NormInject="ppppppuuu",NormPlain="ppppppuuu",
           Sparse="pppuup",Causal="pppuup",MixUp="ppppppu",MixDown="pppuuuup")

# HIP argument types alone don't constrain the GGUF decoder or the address
# arithmetic in a thread block. Bind geometry once, independent of the model.
# Each tuple contains (operation, threads, tile, legal token range, fixed shape).
CONTRACTS = {
    "iqd_half_10_full": ("Iq3Xxs",256,[64,512],(128,8192),None),
    "iqd_raw_10":       ("Iq3Xxs",256,[64,512],(128,8192),None),
    "iqd_raw_12":       ("Iq3S",256,[64,512],(128,8192),None),
    "iqd_stream_10":    ("Iq3Xxs",256,[64,512],(128,8192),None),
    "iqd_stream_12":    ("Iq3S",256,[64,512],(128,8192),None),
    "sp_proj_q8_short": ("Q8",256,[64,256],(128,256),None),
    "sp_proj_q8_stream":("Q8",256,[64,512],(257,8192),None),
    "p16x_norm_vector": ("NormHalf",256,None,(128,1024),(6656,0)),
    "normx_tile_io":    ("NormInject",256,None,(256,895),(2048,4)),
    "gqa_shared_d128_tile":    ("DenseKv",128,None,(128,1024),(128,2)),
    "gqa_shared_d256_stash":   ("DenseKv",128,None,(128,8192),(256,1)),
    "gqa_shared_list256_pack": ("ListedKv",32,None,(128,8192),(256,1)),
    "gqa_split_k4v4":          ("SplitKv",32,None,(17,64),(256,1)),
    "si8p_short": ("D4Pair",128,[16,64],(9,128),(2048,256)),
}


def check_geometry(r, shapes):
    symbol=r["symbol"]
    if symbol not in CONTRACTS:
        raise ValueError("unregistered kernel "+symbol)
    op, threads, tile, (lo,hi), fixed=CONTRACTS[symbol]
    if (r["op"],r["threads"],r.get("tile"))!=(op,threads,tile):
        raise ValueError("kernel format or geometry mismatch "+symbol)
    if not lo<=r["range"][0]<=r["range"][1]<=hi:
        raise ValueError("unsupported batch "+symbol)
    if fixed is not None:
        if shapes!=[fixed]:
            raise ValueError("unsupported shape "+symbol)
    elif any(k%256 or not rows or rows%64 for k,rows in shapes) or len(set(shapes))!=len(shapes):
        raise ValueError("invalid projection shape "+symbol)
    if op=="D4Pair" and (r["range"]!=[9,128] or r["group"]!="kvpair"):
        raise ValueError("paired entry point and rule must cover identical batches")


def catalog(recipe):
    """Keep symbol binding out of the inference loop. No user defined code."""
    images, rows, checks = [], [], {}
    if not 0<len(recipe["rules"])<=64:
        raise ValueError("bad rule count")
    for r in recipe["rules"]:
        op, symbol, group = (r[k] for k in ("op","symbol","group"))
        if not re.fullmatch("[a-z0-9_]+",symbol) or not re.fullmatch("[a-z0-9_]+",group):
            raise ValueError("invalid kernel identifier")
        if r["image"] not in images:
            images.append(r["image"])
        index=images.index(r["image"])
        if symbol in checks:
            raise ValueError("ambiguous symbol "+symbol)
        if r["image"] not in recipe["images"]:
            raise ValueError("unbound image "+r["image"])
        shapes=[tuple(s) for s in r["shapes"]]
        tile=r.get("tile")
        if (len(r["range"])!=2 or not all(type(x)==int for x in r["range"]) or not shapes or
            not all(len(s)==2 and all(type(x)==int and 0<=x<=65536 for x in s) and s[0] for s in shapes)
            or r["threads"] not in (32,64,128,256,512,1024)):
            raise ValueError("unsupported rule "+symbol)
        if tile is not None and (len(tile)!=2 or not all(type(x)==int and 0<x<=1024 for x in tile)
                                 or any(s[1]==0 for s in shapes)):
            raise ValueError("invalid grid")
        check_geometry(r,shapes)
        checks[symbol]=(index,ABI[op])
        spec=f"Some({tile})" if tile else "None"
        full = str(symbol.endswith("_full")).lower()
        rows.append(f'Rule{{group:"{group}",symbol:c"{symbol}",full:{full},op:Op::{op},shapes:&{shapes},'
                    f'range:{r["range"]},tile:{spec},threads:{r["threads"]},image:{index}}}')
    data=',\n'.join(f'include_bytes!("shared{i}.hsaco")' for i in range(len(images)))
    rules=',\n'.join(rows)
    return images, checks, f"static IMAGES:&[&[u8]]=&[{data}];\nstatic RULES:&[Rule]=&[\n{rules}\n];\n"


def stage(root, dst, recipe, out):
    prior = root/"pipeline/p3"
    series.verify(prior)
    if dst.parent.resolve()!=Path("target").resolve() or not re.fullmatch("lab-shared-[a-z0-9]+",dst.name):
        raise ValueError("isolation required")
    spec=load(recipe)
    images,checks,rules=catalog(spec)
    manifest=load(SOURCE/"experiment-sha.json")
    manifest.update({"crates/spud/"+k:v for k,v in load(SOURCE/"pipeline-sha.json").items()})
    for path, value in manifest.items():
        if sha(SOURCE/path)!=value:
            raise ValueError("P3 source mismatch "+path)
    shutil.copytree(SOURCE,dst)
    base=dst/"crates/spud"
    module=base/GPU/"shared"
    module.mkdir()
    files={}
    def edit(name,*edits):
        path=base/name
        data=path.read_text("utf8")
        for target,value in edits:
            if data.count(target)!=1:
                raise ValueError("unexpected source in "+name+" "+target)
            data=data.replace(target,value)
        path.write_text(data,encoding="utf8",newline="\n")
    shutil.copyfile(HERE/"shared.rs",module/"mod.rs")
    shutil.copyfile(COMMON/"dispatch.rs",module/"dispatch.rs")
    (module/"catalog.rs").write_text(rules,encoding="utf8",newline="\n")
    inject,units,aliases,selected=[],[],[],[]
    for ix,key in enumerate(images):
        obj=Path(spec["images"][key])
        if not obj.resolve().is_relative_to(Path("target").resolve()) or obj.suffix not in (".co",".hsaco"):
            raise ValueError("use local compiled code objects")
        name="shared"+str(ix)
        shutil.copyfile(obj,module/(name+".hsaco"))
        if sha(obj)!=sha(module/(name+".hsaco")):
            raise ValueError("copy mismatch")
        files[key]=dict(path=str(obj),sha256=sha(obj),linked=name)
        units.append('"'+name+'"')
        aliases.append(f'"{name}" => "Shared({ix})",')
        path=f"{GPU}shared/{name}.hsaco"
        inject.extend([f'    println!("cargo::rerun-if-changed={path}");',
                       f'    std::fs::copy("{path}",dir.join("{name}.hsaco")).unwrap();'])
    for sym,(ix,abi) in checks.items():
        selected.append(f'                ("shared{ix}","{sym}") => assert_eq!(kernel.signature.as_str(),"{abi}"),')
    save(out/"images.json",files)
    marker='    for module in ["kernels", "vision", "mmq", "gqa16", "quants", "pipeline", "routed","hcdown"] {'
    edit("build.rs",
         (marker, "\n".join(inject)+"\n"+marker[:-3]+", "+", ".join(units)+"] {"),
         ("            let signature = &kernel.signature;",
          "            match (module,name) {\n"+"\n".join(selected)+
          '\n                _ if module.starts_with("shared") => continue,\n                _ => (),\n            }\n            let signature = &kernel.signature;'),
         ('                "hcdown" => "HcDown",','                "hcdown" => "HcDown",\n                '+"\n                ".join(aliases)),
         ('    src.push_str("_=>anyhow::bail!', '    for name in '+json.dumps(sorted(checks))+
          ' {assert!(symbols.contains(name),"missing {name}");}\n    src.push_str("_=>anyhow::bail!'))
    edit(GPU+"mod.rs",("mod pipeline;","mod pipeline;\nmod shared;"),
         ("    pipeline: pipeline::Experiment,","    shared: shared::Shared,\n    pipeline: pipeline::Experiment,"),
         ("        let kernels = load_kernels(&module, dense, &pipeline)?;",
          "        let shared=shared::Shared::load()?;\n        let kernels=load_kernels(&module,dense,&pipeline,&shared)?;"),
         ("            pipeline,","            shared,\n            pipeline,"))
    edit(GPU+"launch.rs",("    HcDown,\n}","    HcDown,\n    Shared(usize),\n}"),
         ("pipeline: &pipeline::Experiment)","pipeline: &pipeline::Experiment, shared: &shared::Shared)"),
         ("            Unit::Core => device.module(),",
          "            Unit::Shared(i) if shared.modules[i].is_null()=>continue,\n            Unit::Shared(i)=>shared.modules[i],\n            Unit::Core => device.module(),"),
         ("        let (name, [blocks,rows], marker) = if self.pipeline.enabled() && stream.is_null()",
          """        let candidate = if self.shared.active() && stream.is_null()
            && self.capture.get().is_null() && self.window.is_none() && self.policy.prompt16 {
            self.shared.choose(name,[blocks,rows],threads,args)
        } else {None};
        let (name, [blocks,rows], marker) = if let Some(ref hit)=candidate {
            (hit.name,hit.grid,0)
        } else if self.pipeline.enabled() && stream.is_null()"""),
         ("let threads=if marker == 4096 {pipeline::HD_THREADS} else {threads};",
          "let threads=if let Some(ref hit)=candidate {hit.threads} else if marker == 4096 {pipeline::HD_THREADS} else {threads};"),
         ("            if marker != 0 {","            if let Some(ref hit)=candidate {self.shared.record(hit);}\n            if marker != 0 {"))
    if spec.get("reuse"):
        from shapes.apply import stage as add_reuse
        add_reuse(base)
    if any(rule["op"]=="D4Pair" for rule in spec["rules"]):
        from int8.apply import stage as add_pair
        add_pair(base)
    changes=[]
    # Cover the complete staged Rust tree, including any call-site adjustments.
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix not in (".rs",".hsaco"):
            continue
        name=path.relative_to(dst).as_posix()
        manifest[name]=sha(path)
        old=SOURCE/name
        if path.suffix==".rs" and (not old.exists() or sha(old)!=manifest[name]):
            changes.extend(difflib.unified_diff(old.read_text("utf8").splitlines(True) if old.exists() else [],
                path.read_text("utf8").splitlines(True), "p3/"+name, "shared/"+name))
    (out/"staged.patch").write_text("".join(changes),encoding="utf8")
    save(dst/"shared-sha.json",manifest)
    shutil.copyfile(dst/"shared-sha.json",out/"shared-sha.json")


def check(root,out):
    data=(out/"spud-shared.exe").read_bytes()
    records=[]
    for file in sorted((out/"linked").glob("*.hsaco")):
        origin=root/"pipeline/p3/linked"/file.name
        if not file.stem.startswith("shared") and (not origin.exists() or sha(origin)!=sha(file)):
            raise ValueError("changed baseline image "+file.name)
        count=data.count(file.read_bytes())
        if count!=1:
            raise ValueError("unexpected embedded occurrences "+file.name)
        records.append(dict(unit=file.stem,sha256=sha(file),count=count))
    for meta in load(out/"images.json").values():
        if sha(out/"linked"/(meta["linked"]+".hsaco"))!=meta["sha256"]:
            raise ValueError("experiment code object mismatch")
    if len(records)!=8+len(load(out/"images.json")):
        raise ValueError("unexpected number of linked objects")
    write(out/"embedded.csv",records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("tag")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    dest=a.root/"shared"/a.tag
    if a.check:
        check(a.root,dest)
    else:
        stage(a.root, Path("target")/("lab-shared-"+a.tag), dest/"recipe.json",dest)
