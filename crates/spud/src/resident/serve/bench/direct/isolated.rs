//! Use the same full-allocation scanner and scoring rule as direct tuning.
//! Only test builds can execute the sweep. Never persist the selected settings.
use super::*;
use crate::{Cli, Command};
use clap::CommandFactory;
use std::env;

#[test]
#[ignore = "requires one direct HIP model and a private placement plan"]
fn matrix_direct_optimizer() -> Result<()> {
    let argv: Vec<String> = serde_json::from_str(&env::var("SPUD_MATRIX_DIRECT")?)?;
    let caps: Vec<u64> = serde_json::from_str(&env::var("SPUD_MATRIX_COUNTS")?)?;
    ensure!(!caps.is_empty() && caps[0] > 0 && caps.windows(2).all(|w| w[0] < w[1]));
    let matches = Cli::command().try_get_matches_from(&argv)?;
    let args = matches.subcommand().context("expected serve")?.1;
    let Command::Serve(mut server) = Cli::from_arg_matches(&matches)?.command else {
        bail!("expected a direct text plan");
    };
    ensure!(
        server.profile.no_profile
            && server.direct_draft().is_none()
            && server.limits.nc_mtp.is_none()
            && server.limits.mmproj.is_none()
            && server.limits.gpu_mib.is_none()
            && !server.depth.enabled()
    );
    let mut model = server.limits.open_model(true)?;
    ensure!(model.spec.is_nemochonk() || model.spec.family_id == spud_format::families::muse::ID);
    server.limits.family_defaults(&model.spec, args);
    server.resolve_direct(&model, args)?;
    let base = DirectSettings::from_limits(&server.limits);
    let mut body = workload::reference(&model, &server.model_id, base.ctx.min(4096))?;
    body["max_tokens"] = json!(workload::DECODE);
    let mut warm = input(&server.model_id, "List the first ten even numbers.", 16);
    for req in [&mut body, &mut warm] {
        req["reasoning_effort"] = json!("low");
        req["seed"] = json!(42);
    }
    let measure = Measure {
        checkpoint: false,
        body,
        warm,
        runs: 3,
        margin: plan::MIN_GPU_MARGIN_MIB * MIB,
        reference: scan::reference()?,
    };
    let mode = if base.ngram { "ngram" } else { "off" };
    let mut rows = vec![];
    let mut expected = None;
    let mut sweep = placement::Schedule::new(caps)?;
    let mut next = sweep.first();
    while let Some(cap) = next {
        let mut options = Server::from_arg_matches(args)?;
        plan::locks::Locks::apply(&mut options.limits, args)?;
        let settings = DirectSettings {
            gpu_mib: Some(cap),
            ..base
        };
        options.limits.auto_tile = false;
        options.limits.gpu_mib = settings.gpu_mib;
        options.limits.host_headroom_mib = settings.host_headroom_mib;
        options.limits.prefill_chunk = settings.prefill_chunk;
        options.limits.ngram = settings.ngram;
        let mut row = json!({"settings":settings,"ok":false,"mode":mode});
        row["pressure_before"] = placement::pressure()?;
        let start = Instant::now();
        let mut worker = match Direct::load(options, model) {
            Ok(worker) => worker,
            Err(e) => {
                row["rejected"] = json!(format!("{e:#}"));
                row["next"] = Value::Null;
                eprintln!("DIRECT {row}");
                // A failed load consumes the verified model. Never retry with
                // a larger cap or silently convert a failed run into a winner.
                if e.downcast_ref::<plan::GpuShort>().is_none() {
                    return Err(e);
                }
                break;
            }
        };
        row["load_s"] = json!(start.elapsed().as_secs_f64());
        let result = (|| -> Result<()> {
            let before = worker.scan(measure.reference)?;
            row["before"] = json!(before);
            ensure!(before.slow_bytes == 0, "displaced allocation at load");
            measure.trial(&mut worker, settings, mode, &mut row, None)?;
            let after = worker.scan(measure.reference)?;
            row["after"] = json!(after);
            ensure!(after.slow_bytes == 0, "displaced allocation after decode");
            let live = placement::pressure()?;
            let need = placement::deficit(&live, measure.margin);
            row["pressure_loaded"] = live;
            if need > 0 {
                row["shortfall"] = need.into();
                bail!("late device pressure");
            }
            let digest = row["samples"][0]["tokens_sha256"]
                .as_str()
                .context("missing token digest")?;
            ensure!(
                expected.get_or_insert_with(|| digest.to_owned()) == digest,
                "placement changed output"
            );
            Ok(())
        })();
        row["elapsed_s"] = json!(start.elapsed().as_secs_f64());
        if let Err(e) = result {
            row["ok"] = false.into();
            row["rejected"] = json!(format!("{e:#}"));
            let shortage = ["before", "scan", "after"]
                .iter()
                .map(|k| row[k]["slow_bytes"].as_u64().unwrap_or(0))
                .fold(row["shortfall"].as_u64().unwrap_or(0), u64::max);
            if shortage == 0 {
                eprintln!("DIRECT {row}");
                return Err(e);
            }
            next = sweep.next(cap, false, shortage, MIB)?;
            row["next"] = json!(next);
            eprintln!("DIRECT {row}");
            model = worker.release()?;
            continue;
        }
        next = sweep.next(cap, true, 0, MIB)?;
        row["next"] = json!(next);
        eprintln!("DIRECT {row}");
        model = worker.release()?;
        rows.push(row);
    }
    let best = choose(&rows).context("no healthy direct placement")?;
    eprintln!("SELECTION {}", rows[best]["settings"]);
    Ok(())
}
