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

## Muse and Nano workspace reuse

The [shared GPU workspace](../crates/spud/src/ops/workspace.rs) can borrow unused rows at the end of a global KV bank. It excludes sliding windows. Committed rows stay on the GPU. Each automatic worker reserves the full requested output and verification lookahead before borrowing space for decode. Setting the prompt tile explicitly disables automatic loans from KV banks.

* Muse reports the saved base tile in `tile` and the effective cold prefill width in `prompt_tile`. A wider tile must fit every temporary buffer and process the entire cold prefix at once. Cached prompts and prefixes above 2,048 rows keep the base tile. The final token runs after the checkpoint with the regular decode buffers. Larger batches can change floating-point reductions. For decode, `replica_layers` counts complete staged layers retained across steps, including their FFN matrices. The DFlash-2 path can compact scratch and reuse hidden-state capture rows beyond the active verification rows. When only one host layer remains, the staging slab can retain that layer for the response. Replica setup is included in prefill and time to first token. A model that already keeps every layer resident has no layers to copy. Measure the optional DFlash-2 build separately with the same draft on both sides.
* Nano can lend both target KV and index cache tails to the existing expert cache during text decode without a companion or external draft. `kv_loan_start` gives the first eligible row. `borrowed_slots` includes the existing scratch loans. The GPU demand cache owns both expert addresses after warm-up. Host replacement skips each layer with an active GPU cache so eviction cannot restore an obsolete address. Compare `decode_mapped_gb_per_tok` together with `decode_promotion_gb_per_tok`. They estimate logical traffic and do not measure bus throughput.

Run the ignored `device_nano_demand_replay` test with `SPUD_PPL_MODEL` pointing at Nano to compare routes, verification and FP32 logits with demand caching disabled. This includes scratch-only and KV-backed runs.

For a paired run, start each arm from separate copies of the same saved profiles and identical initial expert history. Alternate tasks to avoid prefix hits. Check generated token digests and reported GPU bytes. Separately replay a prompt to exercise restoration, and exclude the replay from throughput comparisons.

### DFlash-2 verification width

The Windows packages include `dflash-eval`. This path is only active when a compatible external draft is selected. Muse and Nano SWIM-S accept a process-local `SPUD_DFLASH_GUESSES` value from 1 to 8. The default is 2. The separate Qwen4 graph and causal Nano draft keep their own schedules. Start a new worker for each setting and keep the same saved draft profile. This override leaves the profile and memory budget unchanged. For example, set `$env:SPUD_DFLASH_GUESSES='3'` before starting the worker and clear it with `Remove-Item Env:SPUD_DFLASH_GUESSES` afterwards.

A proposal stays inside the remaining output limit. Muse keeps the proposal inside one 16-position attention split until the dense verifier reaches its 128-partition limit at 2,048 tokens. It can then use the full requested window across those boundaries. Muse verifies up to nine rows including the anchor, limited by the available attention scratch. With compact decode scratch it projects the whole vocabulary batch together. The portable IQ3_XXS verifier reuses decoded weights across rows and shares each input across two output channels for 2–5 rows or four for 6–9. Wider Q5_K and IQ3_S matrices with 6,656 input columns and IQ2_XS matrices with 4,096 input columns use a single pass over the same verification window when the output width is at least 4,096 and divisible by four. These projections keep the single-row Q8_1 packing and reduction order. For wider proposals Muse counts how often the first four tokens matched in the last 32 eligible rounds. Up to four matches starts verification with three rows, five through twelve with four, and more uses the full available batch. A match can continue into the remaining rows. This history is local to the request. Nano verifies at most three to respect its recurrent rollback depth. Wider proposals continue in groups only when the preceding target prediction matches the next anchor. The first disagreement ends the round. Both samplers draw by absolute output position.

The worker's `lookup.flash.widths` histogram counts rounds by number of proposed tokens. `batch_rows` is the maximum number of target rows per verification call, `split_rounds` counts rounds where recent acceptance reduced the initial batch cap, `batches` counts actual calls and `verified_rows` includes anchors and rejected rows checked by the target. Keep `lookup.accepted`, `lookup.proposed`, `proposal_s` and `verification_s` alongside throughput. More accepted tokens per round can cost more verification time. Compare full output hashes and actual generated counts separately for prose, math and code.
