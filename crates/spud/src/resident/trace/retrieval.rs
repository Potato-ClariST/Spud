//! Audit the last question of a fixed-ID long prompt. Interventions only
//! alter test launches, after checking the production ranking against the CPU.
use super::*;
use serde_json::{Value, json};
use std::ops::Range;

pub(in crate::resident) struct Retrieval {
    question: Range<usize>,
    pools: Range<usize>,
    intervention: Intervention,
    layers: Vec<Value>,
}

#[derive(Clone, Copy, PartialEq)]
enum Intervention {
    Natural,
    Include,
    Exclude,
}

fn change(scores: &mut [f32], pools: Range<usize>, intervention: Intervention) {
    match intervention {
        Intervention::Natural => (),
        Intervention::Include => scores[pools].fill(f32::MAX),
        Intervention::Exclude => scores[pools].fill(f32::MIN),
    }
}

impl Retrieval {
    pub(in crate::resident) fn inspect(
        &mut self,
        index: usize,
        rows: Range<usize>,
        blocks: Span,
        queries: Span,
        scores: Span,
        positions: Span,
    ) -> Result<()> {
        let stride = scores.size() / 4 / rows.len();
        for pos in rows.clone().filter(|pos| self.question.contains(pos)) {
            let row = pos - rows.start;
            let n = pos + 1;
            let count = n / 4;
            ensure!(self.pools.end <= count && count >= self.pools.len() + 512);
            let mut s = vec![0f32; count];
            scores.floats(row * stride, count).read(&mut s)?;
            ensure!(s.iter().all(|x| x.is_finite()));
            let slot = positions.floats(row * 2052, 2052);
            let mut actual = [0u32; 2052];
            slot.read(&mut actual)?;
            let expected = selected(&s, n);
            ensure!(
                actual[2051] == 0 && actual[..expected.len()] == expected,
                "GPU ranking disagrees at layer {index}, position {pos}"
            );
            let ranks: Vec<_> = self
                .pools
                .clone()
                .map(|id| {
                    1 + s
                        .iter()
                        .enumerate()
                        .filter(|&(i, x)| *x > s[id] || (*x == s[id] && i < id))
                        .count()
                })
                .collect();
            let mut result = json!({"layer":4*index+3,"pos":pos,"ranks":ranks});
            if n == self.question.end {
                // Independent FP64 dots on the actual, rotated keys. Test the
                // arithmetic separately from exact selection on shared scores.
                let mut keys = vec![0f32; count * 128];
                blocks.read(&mut keys)?;
                let mut q = [0f32; 512];
                queries.floats(row * 512, 512).read(&mut q)?;
                let reference: Vec<f32> = keys
                    .as_chunks::<128>()
                    .0
                    .iter()
                    .map(|key| {
                        q.as_chunks::<128>()
                            .0
                            .iter()
                            .map(|head| {
                                head.iter()
                                    .zip(key)
                                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                                    .sum::<f64>()
                                    .max(0.)
                            })
                            .sum::<f64>() as f32
                    })
                    .collect();
                let err = crate::relative(&reference, &s);
                ensure!(err <= 1e-5, "index scores {err}");
                result["score_rel_l2"] = json!(err);
                result["fp64_same_pools"] = json!(selected(&reference, n) == expected);
            }
            self.layers.push(result);
            if self.intervention != Intervention::Natural {
                change(&mut s, self.pools.clone(), self.intervention);
                let edited = selected(&s, n);
                slot.upload(&edited)?;
            }
        }
        Ok(())
    }
}

#[test]
fn intervention_keeps_causal_tail_and_budget() {
    for intervention in [Intervention::Include, Intervention::Exclude] {
        let mut scores: Vec<_> = (0..600).map(|n| n as f32).collect();
        change(&mut scores, 86..91, intervention);
        let positions = selected(&scores, 2403);
        assert_eq!(positions.len(), 2051);
        assert_eq!(&positions[2048..], &[2400, 2401, 2402]);
        assert!(positions.windows(2).all(|w| w[0] < w[1]));
        for p in 344..364 {
            assert_eq!(
                positions.contains(&p),
                intervention == Intervention::Include
            );
        }
    }
}

// Rotate 128 complete distractor definitions. Preserve their token
// multiset, all comments, the rule's position and the exact question.
fn reorder(tile: &[u32], question: usize, shift: usize) -> Result<Vec<u32>> {
    let mut result = tile.to_vec();
    if shift == 0 {
        return Ok(result);
    }
    let starts: Vec<_> = tile[..question]
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| (w == [727, 4238, 62]).then_some(i))
        .collect();
    ensure!(starts.len() >= 128 && shift < 128);
    let last = *starts.last().unwrap();
    let end = last
        + tile[last..question]
            .iter()
            .position(|&id| id == 271)
            .context("missing function terminator")?
        + 1;
    let start = starts[starts.len() - 128];
    let split = starts[starts.len() - 128 + shift];
    result[start..end].rotate_left(split - start);
    Ok(result)
}

#[test]
#[ignore = "requires verified UD-IQ4_XS, gfx1201 and phase_e.py fixtures"]
fn trace_retrieval() -> Result<()> {
    trace(4096, "retrieval.jsonl")
}

#[test]
#[ignore = "same fixtures as trace_retrieval, matched 256-row stock schedule"]
fn matched_retrieval() -> Result<()> {
    trace(256, "matched.jsonl")
}

fn trace(batch: usize, report: &str) -> Result<()> {
    let mut limits = replay_limits("retrieval", 262144, 3270, 4096)?;
    limits.kernels.gpu_prompt_groups = true;
    limits.kernels.packed_kv = true;
    let pack = Model::open(&limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &p, limits.ctx as usize, threads)?;
    ensure!(rt.cache.values == plan::KvValue::Q8 && rt.gpu.policy.scan && rt.quantized);
    let folder = PathBuf::from(env::var("SPUD_QUALITY_DIR")?);
    let mut output = File::create(folder.join(report))?;
    let rule = crate::tokenizer::encode(
        &pack.inventory.tokenizer,
        "# The copper tariff charges 23 per unit plus a flat fee of 19.\n",
    )?;
    let query = crate::tokenizer::encode(
        &pack.inventory.tokenizer,
        "def copper_tariff(units):\n    \"\"\"Compute the copper charge according to the tariff rule above.\"\"\"\n    return",
    )?;
    let guard = || run::guard(&hip::readings()?, limits.host_headroom_mib << 20);
    for (file, name) in [("long.txt", "mid128"), ("mid.txt", "middle")] {
        let data = fs::read_to_string(folder.join(file))?;
        let mut row = data
            .lines()
            .next()
            .context("empty panel")?
            .split_whitespace();
        ensure!(row.next() == Some(name) && row.next() == Some("32"));
        let n = row.next().context("missing size")?.parse::<usize>()?;
        let ids = row.map(str::parse::<u32>).collect::<Result<Vec<_>, _>>()?;
        ensure!(ids.len() == n && n.is_multiple_of(rt.tile) && (32768..=262144).contains(&n));
        let at = n / 2;
        ensure!(ids[at..].starts_with(&rule) && ids.ends_with(&query));
        let question = n - query.len()..n;
        let pools = at / 4..(at + rule.len()).div_ceil(4);
        let last = n - batch;
        let mut cursor = Cursor::START;
        rt.cache.mutable().clear()?;
        rt.track_experts()?;
        for i in (0..last).step_by(batch) {
            let j = i + batch;
            rt.chunk_with_next(
                &pack,
                &mut cursor,
                (&ids[i..j], &ids[j..j + batch]),
                false,
                None,
                guard,
            )?;
            guard()?;
        }
        let checkpoint = rt.cache.checkpoint(cursor)?;
        let counts = rt.route_counts.clone();
        let mut baseline = None;
        for (mode, intervention, shift) in [
            ("baseline", Intervention::Natural, 0),
            ("include", Intervention::Include, 0),
            ("exclude", Intervention::Exclude, 0),
            ("scalar_attention", Intervention::Natural, 0),
            ("serial_scan", Intervention::Natural, 0),
            ("rotate_32", Intervention::Natural, 32),
            ("rotate_64", Intervention::Natural, 64),
            ("rotate_96", Intervention::Natural, 96),
            ("repeat", Intervention::Natural, 0),
        ] {
            if batch == 256 && shift != 0 {
                continue; // 128 complete definitions do not fit in the last batch.
            }
            cursor = rt.cache.restore(&checkpoint)?;
            rt.route_counts = counts.clone();
            let tile = reorder(&ids[last..], question.start - last, shift)?;
            rt.gpu.policy.scan = mode != "serial_scan";
            rt.gpu.policy.scalar_attention = mode == "scalar_attention";
            rt.gpu.diagnostics.retrieval = Some(
                Retrieval {
                    question: question.clone(),
                    pools: pools.clone(),
                    intervention,
                    layers: vec![],
                }
                .into(),
            );
            let mut states = vec![];
            let mut tap = |_: usize, streams: Span| {
                let mut last_row = vec![0f32; 8192];
                streams
                    .floats((n - last - 1) * 8192, 8192)
                    .read(&mut last_row)?;
                ensure!(last_row.iter().all(|v| v.is_finite()));
                states.push(last_row);
                Ok(())
            };
            let logits = rt.chunk(&pack, &mut cursor, &tile, true, Some(&mut tap), guard)?;
            let trace = rt.gpu.diagnostics.retrieval.take().unwrap().into_inner();
            ensure!(trace.layers.len() == 10 * query.len() && states.len() == 40);
            if baseline.is_none() {
                baseline = Some((
                    states.clone(),
                    logits.clone(),
                    rt.cache.checkpoint(cursor)?.mutable,
                ));
            }
            let (before, original, mutable) = baseline.as_ref().unwrap();
            let drift: Vec<_> = states
                .iter()
                .zip(before.iter())
                .map(|(x, y)| crate::relative(y, x))
                .collect();
            if mode == "repeat" {
                ensure!(
                    logits == *original
                        && *before == states
                        && rt.cache.checkpoint(cursor)?.mutable == *mutable,
                    "checkpoint replay changed"
                );
            }
            let top = crate::best(&logits);
            let margin = logits[7896] - logits[4238]; // space-prefixed units and rate
            rt.promote_experts()?;
            let mut generated = vec![top];
            while generated.len() < 32 {
                let id = *generated.last().unwrap();
                if chat::terminal(id)
                    || crate::tokenizer::piece(&pack.inventory.tokenizer, id)?.contains(&b'\n')
                {
                    break;
                }
                let next = rt.step(&pack, &mut cursor, id, true, None)?;
                generated.push(crate::best(&next));
            }
            rt.undo_promotions()?;
            let record = json!({"case":name,"mode":mode,"tokens":n,"rule":at,"blocks":pools.len(),"batch":batch,
                "top":top,"generated":generated,"units_minus_rate":margin,"delta_logits":crate::relative(original,&logits),
                "last_row_layer_drift":drift,"queries":trace.layers});
            writeln!(output, "{record}")?;
            eprintln!("{name} {mode} top={top} margin={margin:.5}");
            guard()?;
        }
        rt.gpu.policy.scan = true;
        rt.gpu.policy.scalar_attention = false;
    }
    Ok(())
}
