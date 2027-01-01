use super::*;

pub(super) fn panel(o: &Options) -> Result<Vec<(String, Value)>> {
    if let Some(p) = &o.prompt_file {
        return Ok(vec![("file".into(), json!(digest(fs::read(p)?)))]);
    }
    ensure!(
        !matches!(o.suite, Kv | Split),
        "provide --prompt-file with the retrieval fixture"
    );
    let mut rows = vec![
        (
            "python".to_owned(),
            json!(include_str!("../python-prefix.txt").replace("\r\n", "\n")),
        ),
        (
            "rust".to_owned(),
            json!(include_str!("../rust-prefix.txt").replace("\r\n", "\n")),
        ),
    ];
    if !o.cases.is_empty() {
        rows.push(("edit".into(), cases::DATA["edit"].clone()));
        for (k, v) in cases::DATA["general"].as_object().unwrap() {
            rows.push((k.clone(), v.clone()))
        }
        rows.retain(|(k, _)| o.cases.contains(k));
    }
    Ok(rows)
}
pub(super) fn configuration(o: &Options, mode: &str) -> Result<(Command, u32, &'static str)> {
    let mut tile = 2048;
    let mut kv = "q8";
    let mut experts = 3270;
    let mtp = match o.suite {
        Kv => {
            kv = if mode.ends_with("nvfp4") {
                "nvfp4"
            } else if mode.ends_with("q4") {
                "q4"
            } else {
                "q8"
            };
            if !mode.starts_with("mtp") {
                tile = 4096;
                experts += match kv {
                    "nvfp4" => 1280 * MIB / (416 * 4096),
                    "q4" => 640 * MIB / (416 * 4096),
                    _ => 0,
                } as u32;
            } else if kv != "q8" {
                tile = 4096
            }
            if mode.starts_with("mtp") { 2 } else { 0 }
        }
        Split => {
            kv = "q4";
            tile = 4096;
            experts = if mode == "dedicated" { 3745 } else { 4022 };
            0
        }
        _ => match mode {
            "plain" => 0,
            "one-full" | "one-short" => 1,
            _ => 2,
        },
    };
    let fixed = if mode == "balanced-q4" {
        None
    } else {
        Some(o.gpu_experts.first().copied().unwrap_or(experts))
    };
    let mut c = o.command(true, fixed, tile, kv)?;
    if mode != "control" && (o.exact_scores || o.control.is_some()) {
        c.arg("--exact-scores");
    }
    if mtp != 0 {
        c.arg(format!("--mtp-{mtp}"));
        if !mode.ends_with("full") {
            c.arg("--mtp-shortlist");
        }
        if o.suite == Refresh {
            c.args(["--mtp-refresh", mode]);
        }
        if mode == "shared" {
            c.arg("--mtp-shared-eh");
        }
    }
    if o.suite == Split || mode == "balanced-q4" {
        c.arg("--balance-experts");
    }
    if mode == "dedicated" {
        c.args(["--dedicated-experts", "277"]);
    }
    Ok((c, mtp, kv))
}
fn check_proposals(m: &Value, depth: u32, gaps: u64, stopped: bool) -> Result<u64> {
    let [zero, one, two]: [u64; 3] = serde_json::from_value(m["accepted"].clone())?;
    ensure!(
        zero <= gaps && one <= gaps && two <= gaps,
        "invalid MTP histogram"
    );
    let rounds = zero + one + two;
    let hits = one + 2 * two;
    let proposed = number(m, "proposed")?;
    let verified = number(m, "verified_rows")?;
    ensure!(
        (gaps..=gaps + u64::from(stopped)).contains(&(rounds + hits))
            && (hits..=u64::from(depth) * rounds).contains(&proposed)
            && (gaps..=u64::from(depth + 1) * rounds).contains(&verified)
            && (depth == 2 || two == 0),
        "inconsistent MTP rounds"
    );
    // Earlier control executables only reported the total proposed count.
    if m.get("first_proposed").is_some() || m.get("second_tested").is_some() {
        let first = number(m, "first_proposed")?;
        let second = proposed
            .checked_sub(first)
            .context("invalid first proposals")?;
        ensure!(
            (one + two..=rounds).contains(&first)
                && (two..=first).contains(&second)
                && (depth == 2 || second == 0)
                && m.get("second_tested").is_none_or(|v| v
                    .as_u64()
                    .is_some_and(|n| (two..=second.min(one + two)).contains(&n))),
            "invalid MTP position counts"
        );
    }
    Ok(verified)
}
fn validate(r: &Value, n: u32, mtp: u32, kv: &str) -> Result<(String, u64)> {
    let ids: Vec<u32> = serde_json::from_value(r["generated"].clone())?;
    let timing = &r["timing"];
    let mem = &r["memory"];
    let p = &r["placement"];
    let stopped = matches!(ids.last(), Some(248044 | 248046));
    let floor = if mem.get("host_headroom").is_some() {
        number(mem, "host_headroom")?
    } else {
        4 << 30
    };
    let gaps = timing["inter_token_ms"]
        .as_array()
        .context("missing token gaps")?;
    ensure!(
        (2..=n as usize).contains(&ids.len())
            && (ids.len() == n as usize || stopped)
            && gaps.len() + 1 == ids.len()
            && gaps.iter().all(|v| v.as_f64().is_some_and(|x| x >= 0.))
            && timing["diagnostic"] == false
            && number(mem, "gpu_allocated")? == number(p, "gpu_required")?
            && number(mem, "min_host_free_sampled")? >= floor
            && r["kv_v"] == kv
            && r["kv_k"] == if kv == "nvfp4" { kv } else { "q8" }
            && r["speculation"]
                == match mtp {
                    1 => "mtp-1",
                    2 => "mtp-2",
                    _ => "off",
                },
        "invalid resident trial"
    );
    let verified = if mtp == 0 {
        ensure!(r["mtp"].is_null(), "unexpected speculative counters");
        gaps.len() as u64
    } else {
        check_proposals(&r["mtp"], mtp, gaps.len() as u64, stopped)?
    };
    let hist: Vec<u64> = serde_json::from_value(r["calls"]["device_routing_by_misses"].clone())?;
    ensure!(
        hist.len() == 9
            && hist.iter().map(|&v| v as u128).sum::<u128>() == 40 * verified as u128
            && verified <= u64::MAX / (8 * 40)
            && verified >= gaps.len() as u64,
        "missing routing counters"
    );
    let mapped = hist.iter().enumerate().map(|(i, n)| i as u64 * n).sum();
    Ok((
        digest(ids.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>()),
        mapped,
    ))
}
pub(super) fn run(
    o: &Options,
    panel: &[(String, Value)],
    out: &mut Results,
    mut modes: Vec<String>,
) -> Result<()> {
    let mut split_bytes = None;
    let control = o
        .control
        .as_ref()
        .map(|p| fs::read(p).map(digest))
        .transpose()?;
    // Old controls only have FP32 and reject both scoring switches.
    let control_has_exact = if let Some(exe) = &o.control {
        let help = Command::new(exe)
            .args(["resident", "--help"])
            .env_remove("SPUD_API_KEY")
            .output()?;
        ensure!(help.status.success(), "cannot inspect control options");
        String::from_utf8_lossy(&help.stdout).contains("--exact-scores")
    } else {
        false
    };
    for run in 0..o.runs {
        for (name, prompt) in panel {
            let limit = if name == "edit" {
                1024
            } else if prompt.is_array() || matches!(o.suite, Kv | Split) {
                512
            } else {
                o.generate
            };
            let mut input = vec![];
            if let Some(file) = &o.prompt_file {
                input.push("--prompt-file".to_owned());
                input.push(file.display().to_string());
            } else if let Some(p) = prompt.as_str() {
                input.push("--prompt".into());
                input.push(p.into());
            } else {
                let pack = crate::Pack::open(&o.model, false)?;
                let encoder = crate::chat::Encoder::new(&pack.inventory.tokenizer)?;
                let mut req =
                    serde_json::from_value(json!({"messages":prompt,"reasoning_effort":"off"}))?;
                let ids = encoder.encode(&mut req)?.ids;
                input.push("--tokens".into());
                input.push(ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
            }
            for mode in &modes {
                out.check(o)?;
                if let Some(p) = &o.prompt_file {
                    ensure!(*prompt == digest(fs::read(p)?), "input changed")
                }
                eprintln!("Pass {}. {name} {mode}", run + 1);
                let (mut c, mtp, kv) = configuration(o, mode)?;
                if mode == "control" {
                    let exe = o.control.as_ref().context("missing control")?;
                    ensure!(
                        Some(digest(fs::read(exe)?)) == control,
                        "control executable changed"
                    );
                    let mut previous = Command::new(exe);
                    // Older comparison executables still require the architecture switch.
                    previous
                        .arg("--rdna4")
                        .args(c.get_args())
                        .env_remove("SPUD_API_KEY");
                    if control_has_exact {
                        previous.arg("--exact-scores");
                    }
                    c = previous;
                }
                let r = output(c.args(&input).arg("--generate").arg(limit.to_string()))?;
                let (hash, mapped) = validate(&r, limit, mtp, kv)?;
                let placement = &r["placement"];
                ensure!(
                    r["ctx"] == o.ctx.unwrap_or(262144)
                        && r["threads"] == 8
                        && r["promotion"]["elastic"] == true
                        && (placement["kernels"]["wmma_scores"] == true)
                            == (!o.exact_scores && control.is_none())
                        && placement["kernels"]["rdna4"] == true
                        && KERNELS
                            .iter()
                            .all(|k| placement["kernels"][k[2..].replace('-', "_")] == true)
                        && number(placement, "gpu_required")?
                            <= o.gpu_mib.unwrap_or(12288).saturating_mul(MIB)
                        && (mtp == 0 || r["mtp"]["shortlist"] == !mode.ends_with("full")),
                    "unexpected resident settings"
                );
                if o.replay_fixtures && run == 0 && mode == "plain" {
                    let dir = o.out.as_ref().unwrap();
                    File::create_new(dir.join(format!("{name}.txt")))?
                        .write_all(prompt.as_str().unwrap().as_bytes())?;
                    serde_json::to_writer(
                        File::create_new(dir.join(format!("plain-{name}.json")))?,
                        &r,
                    )?;
                }
                let key = format!("{name}-{kv}");
                ensure!(
                    *out.refs.entry(key).or_insert_with(|| hash.clone()) == hash,
                    "greedy output changed for {name} {mode}"
                );
                let mem = &r["memory"];
                let t = &r["timing"];
                if o.suite == Split {
                    ensure!(
                        *split_bytes.get_or_insert_with(|| mem["gpu_allocated"].clone())
                            == mem["gpu_allocated"],
                        "split changed allocation"
                    );
                }
                if matches!(o.suite, Kv | Split) {
                    let reserve = &r["placement"]["reserve"];
                    let allocated = number(reserve, "kv_q8")?
                        + number(reserve, "kv_q4")?
                        + reserve["kv_nvfp4"].as_u64().unwrap_or(0);
                    ensure!(
                        r["generated"].as_array().unwrap().len() == 512
                            && allocated
                                == number(&r, "ctx")?
                                    * 10
                                    * match kv {
                                        "q4" => 832,
                                        "nvfp4" => 576,
                                        _ => 1088,
                                    },
                        "unexpected cache size or truncated retrieval"
                    );
                }
                let passed = if matches!(o.suite, Kv | Split) {
                    Some(r["text"].as_str().is_some_and(|s| {
                        s.trim_start().strip_prefix("Marigold").is_some_and(|rest| {
                            !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_')
                        })
                    }))
                } else if prompt.is_array() {
                    let grade = cases::grade(
                        o,
                        name,
                        &Answer {
                            content: r["text"].as_str().unwrap_or("").into(),
                            ..Default::default()
                        },
                    );
                    grade.map(|ok| {
                        ok && matches!(
                            r["generated"]
                                .as_array()
                                .unwrap()
                                .last()
                                .and_then(Value::as_u64),
                            Some(248044 | 248046)
                        )
                    })
                } else {
                    None
                };
                out.emit(json!({"case":name,"control_binary":control,"mode":mode,"run":run,"input_hash":if o.prompt_file.is_some(){prompt.clone()}else{json!(digest(prompt.to_string()))},
                    "output_hash":hash,"passed":passed,"ctx":r["ctx"],"prompt":r["prompt_tokens"],"generated":r["generated"].as_array().unwrap().len(),
                    "kv_k":r["kv_k"],"kv_v":kv,"speculation":r["speculation"],"mtp":r["mtp"],"mapped_triples":mapped,
                    "gpu_experts":r["placement"]["gpu_experts"],"prefill_tile":r["placement"]["reserve"]["prefill_tile"],
                    "gpu_allocated":mem["gpu_allocated"],"peak_dxgi":mem["peak_dxgi_sampled"],"min_host_free":mem["min_host_free_sampled"],
                    "load_s":t["load_s"],"ttft_s":t["loaded_ttft_s"],"decode_tps":t["decode_tps"],"p95_ms":t["p95_ms"],
                    "promotion":r["promotion"],"timing":t,"ple":r["ple"]}))?;
            }
            modes.reverse();
        }
        // Each case should also swap order between consecutive runs.
        if panel.len().is_multiple_of(2) {
            modes.reverse();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_impossible_proposals_and_incomplete_rounds() {
        let m = json!({"accepted":[4,1,3], "first_proposed":7, "proposed":13,
            "second_tested":4, "verified_rows":21});
        assert!(check_proposals(&m, 2, 15, false).is_ok());
        assert!(check_proposals(&m, 2, 14, true).is_ok());
        assert!(check_proposals(&m, 2, 14, false).is_err());
        assert!(check_proposals(&m, 1, 15, false).is_err());
        for (key, value) in [
            ("first_proposed", 5),
            ("second_tested", 2),
            ("verified_rows", 25),
        ] {
            let mut bad = m.clone();
            bad[key] = value.into();
            assert!(check_proposals(&bad, 2, 15, false).is_err());
        }
    }

    #[test]
    fn resident_trial_requires_consistent_routing_timing_and_memory() -> Result<()> {
        let row = json!({"generated":[1,2],"timing":{"inter_token_ms":[1.0],"diagnostic":false},
            "memory":{"gpu_allocated":4,"min_host_free_sampled":3,"host_headroom":2},
            "placement":{"gpu_required":4},"kv_k":"q8","kv_v":"q8","speculation":"off",
            "calls":{"device_routing_by_misses":[32,7,1,0,0,0,0,0,0]}});
        assert_eq!(validate(&row, 2, 0, "q8")?.1, 9);
        assert!(validate(&row, 3, 0, "q8").is_err());
        for (path, value) in [
            ("/calls/device_routing_by_misses/0", json!(u64::MAX)),
            ("/calls/device_routing_by_misses/1", json!(8)),
            ("/memory/min_host_free_sampled", json!(1)),
            ("/placement/gpu_required", json!(5)),
            ("/timing/inter_token_ms/0", json!(-1)),
            ("/timing/diagnostic", json!(true)),
        ] {
            let mut bad = row.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(validate(&bad, 2, 0, "q8").is_err(), "{path}");
        }
        Ok(())
    }
}
