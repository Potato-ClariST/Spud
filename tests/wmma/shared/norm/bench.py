"""Reuse the guarded prompt L0 harness with a byte-verified P3 control."""
import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
HARNESS = HERE.parents[1]/"pipeline/norm/bench.py"
VARIANTS = ("normx_async", "normx_streamio", "normx_tile", "normx_load", "normx_store",
            "normx_queue", "normx_queue_io", "normx_tile_io", "normx_group2", "normx_group4",
            "normx_bias", "normx_bias2")
GROUPS = {"normx_group2": 2, "normx_group4": 4, "normx_bias2": 2}


def load_harness():
    # Use a private instance. The pilot's input generator, pairing, reset,
    # whole-output comparison, telemetry and raw timing records stay intact.
    spec = importlib.util.spec_from_file_location("shared_norm_l0", HARNESS)
    trial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)
    original_grid = trial.grid
    trial.NORMS, trial.GATES, trial.LEGACY = VARIANTS, (), ()
    trial.grid = lambda name, n: ((4*n//GROUPS.get(name, 1), 1) if name in VARIANTS
                                  else original_grid(name, n))
    return trial


def main():
    trial = load_harness()
    args = trial.arguments()
    if args.out.exists():
        raise FileExistsError(f"choose a fresh output directory: {args.out}")
    args.stages = ",".join(s for s in trial.sequence(args.stages) if s != "hc")
    if not args.stages:
        raise ValueError("choose inject, norm or both")
    base = args.root/"pipeline/p3"
    linked = base/"linked/kernels.hsaco"
    args.control = args.control or args.module.with_name("control.hsaco")
    if trial.sha(args.control) != trial.sha(linked) or "norm" in trial.load(base/"selection.json"):
        raise ValueError("expected P3 linked norm_pack_prompt")
    if args.stages in ("weighted", "weighted_pair"):
        from weighted import run
        return run(trial, args)
    if args.stages == "chain":
        from chain import run
        return run(trial, args)
    try:
        trial.run(args)
    finally:
        path = args.out/"plan.json"
        if path.is_file() and not (args.out/"shared.json").exists():
            trial.save(args.out/"shared.json", dict(driver_sha256=trial.sha(__file__),
                       harness_sha256=trial.sha(HARNESS), linked=str(linked), linked_sha256=trial.sha(linked),
                       selection_sha256=trial.sha(base/"selection.json"), threads=256,
                       grid="4*n/group,1", groups={k: GROUPS.get(k, 1) for k in VARIANTS},
                       format="D4", width=2048, streams=4, pitch=260, stride="n+64"))


if __name__ == "__main__":
    main()
