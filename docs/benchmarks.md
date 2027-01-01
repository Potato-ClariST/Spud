# Measuring inference changes

Use an idle GPU. Record the commit, executable hash, model and companion digests, driver, context, memory placement and saved Auto profile. Compare the same inputs and sampling settings. Report prompt processing, time to first token and generation separately. Keep incorrect answers and slower runs in the results.

1. Run [the speed gate](../tests/bench_long_tasks.py) with `--gate` for each affected model using the same saved automatic configuration. Measure writing, mathematics and multi-file coding separately. Compare against the last passing long holdout.
2. For a cumulative improvement of at least 10% in prefill or decode throughput, or a 10% drop in time to first token, retest that task and metric. Report and address confirmed 10% regressions before replacing the baseline.
3. After confirmation, run one [independent long holdout](../tests/bench_long_holdout.py) with rotated prompts. Require more than 65,536 input tokens, zero cache reuse and exact answers before advancing the baseline. Keep holdout prompts out of tuning.

[Short tasks](../tests/quick_tasks.py) measure speed. They provide no long-answer quality guarantee.

## Four-row Qwen4 BasinKV

Build with `cargo build --locked --release -p spud --bin spud --features dflash-eval,portable,basin-four` in the Windows HIP development environment. The optional `basin-four` feature allows a fourth verification row to use the same sparse page cache as the first three. Default builds retain the three-row limit. This does not enable Adaptive decoding or override the planner.

To exercise it, use a Qwen4 pack with an indexed Q6_K draft head. Use a fresh server, an input longer than 36,864 tokens and Q8 K/V. Leave the GPU expert count unpinned. For example, with a compatible model at `$Model` and sufficient available memory, run this in PowerShell.

```powershell
.\target\release\spud.exe serve --model $Model --no-profile --ctx 262144 --gpu-mib 12288 --prefill-chunk 8192 --ple-queue-depth 16 --threads 8 --stream-experts --wide-experts --stage-16 --packed-kv --fused-decode --device-routing --gpu-prompt-groups --elastic-experts --rolling-experts --early-stage --prefetch-experts --paired-mmq --map-embedding --kv-k q8 --kv-v q8 --mtp-2 --mtp-adaptive-vocab --window-cache=true --decode-promote=true --gpu-sampling --replay-delta --mtp-copy=adaptive
```

Check for `BasinKV enabled`, `mtp-2+adaptive` and nonzero extra proposals. At this capacity the ten target layers and staging area account for 778,299,392 device bytes, an increase of 43,520 bytes. The four selector rows can pin at most 2,048 pages in total. A window crossing the hot boundary or exceeding the compiled width still uses staging.

Run `cargo test --release -p spud --features dflash-eval,portable,basin-four --bin spud -- basin_four_rewind --ignored --test-threads=1` on gfx1201 to check full occupancy, partial page tails and overwritten speculative positions. For placement tests use the effective expert count from `optimize --show`, since the planner can redistribute the saved budget when it selects BasinKV.

### Profiling Adaptive verification

For an isolated benchmark, set `SPUD_BENCH_MATRIX` in the server process before running the example above. Use the same model, prompt, seed, GPU budget and worker warm-up for each comparison. Leave the variable unset for normal use. The following lines illustrate the control and an optional candidate.

```powershell
$control = 'dot,compact,pair,two,window-formats,prompt-fast,verify-lru,verify-keep,verify-fit,verify-stable,verify-unique,history256,verify-q6'
$env:SPUD_BENCH_MATRIX = $control + ',stage-cache,move128,third20,core8'
```

* `stage-cache` requires `basin-four` and `window-formats`. After the hot prefix it lends idle BasinKV staging memory to the rolling expert window cache. Only ephemeral cache entries use these addresses. A forward that needs staging recalls the loan first. With this setting, `move128` also allows Adaptive to consider the first promotion after 128 generated tokens under pressure.
* `third20` reduces the required margin for **both** indexed draft winners from 3.5 to 2.0 when no history continuation applies. The existing copy path and terminal checks still apply.
* `core8` or `core16` scores an ordinary indexed draft prefix of 8,192 or 16,384 IDs instead of 49,152 for Adaptive copy. The existing 4,096-entry table includes reserved ranges and IDs from committed history as capacity permits. The HK and full fallbacks are unchanged. The target still scores its full vocabulary. Measure acceptance on each workload.

Worker metrics under `mtp` include aggregate wall seconds for the extra draft prediction and readback (`third_s`), elapsed time and logical mapped bytes of **whole** windows with that prediction (`third_verify_s`, `third_mapped`), and verification counts and seconds indexed by window width 1 through 4 (`width_counts`, `width_verify_s`). These durations overlap the existing draft and verification totals. They cannot be added to them or used as hardware cache counters. Measure token gaps on a single stream and record the minimum DXGI budget margin on each run.
