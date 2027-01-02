use super::*;
use sha2::{Digest, Sha256};

/// Compare the complete FP32 logits and every logical route, including
/// uncommitted rows. Force scratch recall with a prompt tile between loans.
#[test]
#[ignore = "requires Nano, 8192 row workspace and gfx1201"]
fn device_nano_demand_replay() -> Result<()> {
    let model = Model::open(&PathBuf::from(std::env::var("SPUD_PPL_MODEL")?), false)?;
    let args = "spud plan --model x --ctx 262144 --prefill-chunk 8192 --gpu-mib 12700";
    let crate::Command::Plan(mut options) = crate::Cli::try_parse_from(args.split(' '))?.command
    else {
        unreachable!()
    };
    options.limits.ngram = true;
    let preload = std::env::var_os("SPUD_TEST_NANO_PRELOAD").is_some();
    let mut rt = if preload {
        let prior: Vec<_> = (0..model.spec.expert_count())
            .map(|i| ((i * 73 + 17) % 521) as u32)
            .collect();
        Runtime::with_prior(
            &model,
            262144,
            &options.limits,
            &prior,
            true,
            Default::default(),
        )?
    } else {
        Runtime::configured(&model, 262144, Some(&options.limits))?
    };
    ensure!(rt.versions >= 3 && rt.tile > 5);
    let ids: Vec<u32> = (0..2400).map(|i| 1000 + i * 7919 % 50000).collect();
    let mut reference = Vec::new();
    let mut logits = vec![0f32; model.spec.vocab_size];
    let mut scratch_only = 0;
    for (ways, seed, tail) in [
        (0, false, false),
        (4, false, false),
        (24, false, false),
        (32, false, false),
        (32, true, false),
        (64, false, false),
        (64, false, true),
    ] {
        rt.gpu.policy.matrix.seed_empty = seed;
        rt.reset_state()?;
        rt.gpu.policy.matrix.read_ways = ways.min(32);
        rt.gpu.policy.matrix.pair_wide = ways > 32;
        rt.traffic = Default::default();
        rt.loan_end = tail.then_some(ids.len());
        rt.forward(&ids[..2048], false, || false)?;
        rt.warm()?;
        if tail {
            ensure!(scratch_only != 0 && rt.borrowed > scratch_only);
        } else if ways == 64 {
            scratch_only = rt.borrowed;
        }
        if ways == 64 {
            ensure!(rt.pair_ways() > 32 * rt.spec.expert_count() / rt.spec.num_experts());
        }
        let mut expected = if preload {
            let prompt = rt.start_history(true).context("missing heat")?;
            ensure!(
                prompt
                    .iter()
                    .all(|layer| layer.iter().sum::<u32>() == 2048 * rt.spec.top_k() as u32)
            );
            rt.committed.clone()
        } else {
            None
        };
        let mut digest = Sha256::new();
        let mut rejected = 0;
        let mut rows = 0;
        for step in 0..36 {
            if step == 18 {
                let pos = rt.position;
                let saved = rt.committed.take();
                rt.forward(&ids[pos..pos + 17], false, || false)?;
                rt.committed = saved;
                ensure!(rt.full.is_none() && rt.borrowed == 0);
                rt.warm()?;
            }
            let pos = rt.position;
            let width = if step % 5 == 3 { 3 } else { 1 };
            let draws = [sample::GREEDY; 3];
            let start = rt.traffic.demand;
            let predicted = if width == 1 {
                vec![rt.greedy_step(ids[pos], || false)?]
            } else {
                let p = rt.verify(&ids[pos..pos + 3], &draws, || false)?;
                rejected += width - p.len();
                ensure!(rt.traffic.demand[1] == start[1]);
                p
            };
            let mut hash = Sha256::new();
            let mut ordinal = 0;
            for i in 0..rt.trunk() {
                let Some(table) = &rt.layers[i].expert_table else {
                    continue;
                };
                if !table.direct() {
                    continue;
                }
                let count = width * rt.spec.top_k();
                let first = 1 + width + i * count;
                if let Some(rows) = &mut expected {
                    for &id in &rt.record[first..first + predicted.len() * rt.spec.top_k()] {
                        rows[ordinal][id as usize] += 1;
                    }
                    ordinal += 1;
                }
                for &id in &rt.record[first..first + count] {
                    ensure!((id as usize) < rt.spec.num_experts());
                    hash.update(id.to_le_bytes());
                }
            }
            for row in 0..width {
                rt.logits_row(row, &mut logits)?;
                ensure!(logits.iter().all(|v| v.is_finite()));
                for v in &logits {
                    hash.update(v.to_le_bytes());
                }
            }
            rows += width;
            let bits = hash.finalize();
            digest.update(bits);
            let record = (pos, predicted, bits);
            if ways == 0 {
                reference.push(record);
            } else {
                ensure!(
                    reference[step] == record,
                    "routing, greedy or logits differ for {ways}/{step}"
                );
            }
        }
        ensure!(rejected > 0);
        if ways == 64 {
            ensure!(rt.online == 0, "GPU and host replacement overlapped");
        }
        ensure!(rt.committed.take() == expected, "learned rejected routes");
        if ways != 0 {
            ensure!(rt.traffic.demand.iter().all(|n| *n > 0));
        }
        eprintln!(
            "PAIR_REPLAY {}",
            serde_json::json!({"preload":preload,"tail":tail,"ways":ways,"slots":rt.pair_ways(),"seed_empty":seed,"rows":rows,"rejected":rejected,
            "hits_fills":rt.traffic.demand,"vocab":logits.len(),"digest":hex::encode(digest.finalize())})
        );
    }
    rt.reset_state()?;
    Ok(())
}
