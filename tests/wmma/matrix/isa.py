"""Extract static resource and instruction counts from the actual release objects."""
from pathlib import Path
import sys
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import metadata
from report import write


def extract(path):
    text = path.with_suffix(".isa").read_text()
    fields = metadata(path.with_suffix(".notes").read_text())
    for name, m in fields.items():
        if not name.startswith(("dual_", "vr2_", "mv4_", "gl2_", "window_q8k", "pair_q8k", "pair_cache_", "sp_bundle_", "sp_iq", "iqd_", "dec_norm", "dec_residual", "op_top_decode", "dec_merge", "dec_position",
                                "window_groups_", "window_gu_cache_", "window_down_cache_", "routed_gu_iq4", "routed_down_q4", "mmvq_iq3", "mmvq_q5")):
            continue
        marker = "<" + name + ">:"
        start = text.index(marker)
        end = text.find("\n\n", start)
        block = text[start:end if end != -1 else None]
        ins = re.findall(r"(?m)^\s*([a-z]\w+)", block)

        def count(prefix):
            return sum(x.startswith(prefix) for x in ins)

        yield dict(unit=path.name, kernel=name, wave=m["wavefront_size"], vgpr=m["vgpr_count"],
                   sgpr=m["sgpr_count"], lds=m["group_segment_fixed_size"],
                   private=m["private_segment_fixed_size"],
                   spill=m["vgpr_spill_count"]+m["sgpr_spill_count"],
                   scratch=count("scratch_"), dot4=count("v_dot4"), wmma=count("v_wmma_"),
                   global_load=count("global_load"), perm=count("v_perm_b32"),
                   ds=count("ds_"), barrier=count("s_barrier"),
                   fma=count("v_fma"),mul=count("v_mul_f32"),add=count("v_add_f32"))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = [r for unit in ("quants", "kernels") for r in extract(folder/unit)]
    write(Path(sys.argv[2]), rows)
    for row in rows:
        if row["wave"] != 32 or row["spill"] or row["scratch"]:
            print(row)
