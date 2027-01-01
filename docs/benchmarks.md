# Measuring inference changes

Use an idle GPU. Record the commit, executable hash, model and companion digests, driver, context, memory placement and saved Auto profile. Compare the same inputs and sampling settings. Report prompt processing, time to first token and generation separately. Keep incorrect answers and slower runs in the results.

1. Run [the speed gate](../tests/bench_long_tasks.py) with `--gate` for each affected model using the same saved automatic configuration. Measure writing, mathematics and multi-file coding separately. Compare against the last passing long holdout.
2. For a cumulative improvement of at least 10% in prefill or decode throughput, or a 10% drop in time to first token, retest that task and metric. Report and address confirmed 10% regressions before replacing the baseline.
3. After confirmation, run one [independent long holdout](../tests/bench_long_holdout.py) with rotated prompts. Require more than 65,536 input tokens, zero cache reuse and exact answers before advancing the baseline. Keep holdout prompts out of tuning.

[Short tasks](../tests/quick_tasks.py) measure speed. They provide no long-answer quality guarantee.
