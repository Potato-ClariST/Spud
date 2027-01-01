"""Runtime planner for isolated quantized prefill. No production profile reads or writes."""
from dataclasses import dataclass
import math

Q8_TILES = ("full", "narrow", "one", "single", "compact")
GROUPS = ("half", "q8")


@dataclass(frozen=True)
class Projection:
    q: int
    k: int
    r: int
    t: int

    @property
    def key(self):
        return f"{self.q}:{self.k}:{self.r}:{self.t}"

    def valid(self):
        return (self.q in (3,4,5,6,7,10,11,12,20,21,23) and
                0 < self.k < 2**32 and self.k % 256 == 0 and
                0 < self.r < 2**32 and self.r % 64 == 0 and
                self.r*self.k < 2**32 and 1 < self.t <= 2048)


def buffer_bytes(shape, kind):
    if kind == "half":
        return 2*shape.t*shape.k
    if kind == "q8":
        return ((shape.t+15)//16)*(shape.k//32)*640
    raise ValueError("unknown packing")


def make_schedule(modes):
    # One schedule operates on one immutable source in one stream. Each
    # representation is written once. Reuse the scratch after its last reader.
    if any(m not in (*Q8_TILES,"half") for m in modes):
        raise ValueError("not a runtime candidate")
    for kind in GROUPS:
        items = [i for i,m in enumerate(modes) if (m == "half") == (kind == "half")]
        if items:
            yield kind, items


def select(shapes, plan, *, enabled, device, module, capacity):
    """Choose from exact-shape calibration only. None returns to the existing dispatcher."""
    if (not shapes or not all(s.valid() for s in shapes)
            or len({(s.t,s.k) for s in shapes}) != 1):
        return None
    all_half = tuple("half" for _ in shapes)
    x = shapes[0]
    if capacity < buffer_bytes(x,"half"):
        return None
    if (not enabled or device != plan.get("device") or module != plan.get("module")
            or not module or plan.get("arch") != "gfx1201" or plan.get("wave") != 32
            or plan.get("precision") != "native-q8-codes" or capacity < buffer_bytes(x,"q8")):
        return all_half
    # Unknown and ineligible shapes stay on the reference. A mixed schedule
    # pays both pack costs. Do not choose a mixed group on estimated GEMM alone.
    points = [plan.get("points",{}).get(s.key) for s in shapes]
    known = [p for p in points if p is not None]
    if not known:
        return all_half
    for p in known:
        if p.get("mode") not in Q8_TILES or any(not isinstance(p.get(key), (int,float)) or
                not math.isfinite(p[key]) or p[key]<=0 for key in ("q8","half","q8_pack","half_pack")):
            return all_half
    chosen = tuple(p["mode"] if p and p["q8"] < p["half"] else "half" for p in points)
    if chosen == all_half:
        return all_half
    # Unknown matrices will execute with FP16 on either side and cancel out.
    gain = sum(p["half"]-p["q8"] for p,m in zip(points,chosen) if m != "half")
    pack_cost = max(p["q8_pack"] for p in known)
    if "half" not in chosen:
        pack_cost -= min(p["half_pack"] for p in known)
    return chosen if gain > pack_cost else all_half


def launch_plan(gpu, shapes, modes, source, scratch, capacity, weights, outputs, half_route):
    """Bind the single scratch allocation and return ordered HIP jobs for a common input."""
    if not modes or len(shapes)!=len(modes) or len(weights)!=len(modes) or len(outputs)!=len(modes):
        raise ValueError("invalid projection group")
    if len({(s.t,s.k) for s in shapes})!=1 or not all(s.valid() for s in shapes):
        raise ValueError("incompatible input shapes")
    x=shapes[0]
    jobs=[]
    for kind,indices in make_schedule(modes):
        if capacity < buffer_bytes(x,kind):
            raise ValueError("insufficient scratch")
        if kind=="half":
            jobs.append(gpu.kernel("p16_pack",((x.t*x.k+2047)//2048,1),256,source,scratch,x.k,x.k,x.t))
        else:
            jobs.append(gpu.kernel("tile_pack_vec",(x.k//256,(x.t+15)//16),512,source,scratch,x.k,x.t))
        for i in indices:
            s=shapes[i]
            if kind=="half":
                name,nt,rows=half_route(s.q,s.k,s.t)
                jobs.append(gpu.kernel(name,(s.r//64,(s.t+rows-1)//rows),nt,
                                       weights[i],scratch,outputs[i],s.r,s.k,s.t,0))
            else:
                rows=32 if modes[i]=="narrow" else 64
                tile=128 if modes[i]=="compact" else 512
                threads=256 if tile==128 else rows*8
                jobs.append(gpu.kernel(f"tile_{modes[i]}_{s.q}",(s.r//rows,(s.t+tile-1)//tile),
                                       threads,weights[i],scratch,outputs[i],s.k,s.r,s.t))
    return jobs
