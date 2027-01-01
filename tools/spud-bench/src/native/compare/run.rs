use super::*;
pub fn run(o: Options) -> Result<()> {
    let modes = o.variants()?;
    ensure!(
        modes.iter().collect::<std::collections::HashSet<_>>().len() == modes.len(),
        "duplicate benchmark variant"
    );
    if o.replay_fixtures {
        ensure!(
            o.suite == Mtp
                && modes.iter().any(|m| m == "plain")
                && o.cases.is_empty()
                && o.prompt_file.is_none()
                && o.generate == 256
                && o.ctx.unwrap_or(262144) == 262144
                && o.prefill_chunk.unwrap_or(2048) == 2048
                && o.gpu_experts.first().copied().unwrap_or(3270) == 3270,
            "use default MTP settings with plain mode for replay fixtures"
        );
    }
    let resident = matches!(o.suite, Mtp | Projection | Refresh | Kv | Split);
    ensure!(
        o.suite == Placement || o.gpu_experts.len() <= 1,
        "multiple counts require placement"
    );
    ensure!(
        o.suite != Placement || o.modes.is_empty(),
        "use --gpu-experts for placement"
    );
    ensure!(
        o.requests.is_none() || !resident,
        "use --prompt-file for resident trials"
    );
    ensure!(
        o.prompt_file.is_none() || resident,
        "use --requests for streaming trials"
    );
    let mut panel = if resident {
        resident::panel(&o)?
    } else {
        cases::panel(&o)?
    };
    ensure!(
        !panel.is_empty() && o.cases.iter().all(|k| panel.iter().any(|v| v.0 == *k)),
        "no matching tasks or unknown case"
    );
    if let Some(cli) = &o.opencode {
        ensure!(
            matches!(o.suite, Depth | Vocab | Dflash | Placement | History),
            "choose a tool-free streaming suite"
        );
        let ctx = o
            .ctx
            .unwrap_or(if matches!(o.suite, Depth | Placement | Vocab) {
                131072
            } else {
                262144
            });
        opencode::wrap(cli, ctx, &mut panel)?;
    }
    if o.dry_run {
        println!(
            "{}",
            json!({"modes":modes,"cases":panel.iter().map(|p|&p.0).collect::<Vec<_>>(),"runs":o.runs})
        );
        return Ok(());
    }
    if modes.iter().any(|s| s == "dflash2") {
        ensure!(
            cfg!(feature = "dflash-eval") && o.dflash2.is_some(),
            "build with dflash-eval and supply --dflash2"
        )
    }
    if let Some((_, b)) = panel.iter_mut().find(|(n, _)| n == "travel") {
        cases::archive(&o.model, b)?
    }
    let files = identity(&o.model)?;
    if !o.trust_verified {
        crate::Pack::open(&o.model, true)?;
    }
    let writer: Box<dyn Write> = if let Some(dir) = &o.out {
        fs::create_dir_all(dir)?;
        Box::new(File::create_new(dir.join("metrics.jsonl"))?)
    } else {
        Box::new(std::io::stdout())
    };
    let mut out = Results {
        writer,
        files,
        binary: digest(fs::read(engine()?)?),
        expected_trials: panel.len() * modes.len() * o.runs as usize,
        refs: HashMap::new(),
    };
    if resident {
        return resident::run(&o, &panel, &mut out, modes);
    }
    let prior = if o.suite == History && modes.iter().any(|v| v == "seeded") {
        Some(train(&mut o.server("seeded")?)?)
    } else {
        None
    };
    let batch = if o.suite == History { 1 } else { panel.len() };
    let mut modes = modes;
    for run in 0..o.runs {
        for (index, cases) in panel.chunks(batch).enumerate() {
            if index != 0 {
                modes.reverse()
            }
            for mode in &modes {
                eprintln!("Pass {}. {mode}", run + 1);
                out.check(&o)?;
                let mut cmd = o.server(mode)?;
                let _scratch = if mode == "seeded" {
                    Some(
                        prior
                            .as_ref()
                            .context("missing history prior")?
                            .restore(&mut cmd)?,
                    )
                } else {
                    None
                };
                let load = Instant::now();
                let worker = Worker::start(&mut cmd)?;
                let load_s = load.elapsed().as_secs_f64();
                if matches!(o.suite, Xl | Browser) {
                    let mut b = workload::request("warmup", false);
                    b["reasoning_effort"] = "off".into();
                    b["max_tokens"] = 16.into();
                    let (a, _) = worker.request(&b)?;
                    ensure!(matches!(a.content.trim(), "OK" | "OK."), "warmup failed");
                }
                for (name, request) in cases {
                    let mut b = request.clone();
                    if o.requests.is_none() && o.opencode.is_none() {
                        b["seed"] = o.seed.wrapping_add(run).into();
                        if o.suite == Thinking {
                            b["reasoning_effort"] =
                                if mode == "thinking" { "high" } else { "off" }.into();
                            if mode == "greedy" {
                                b["temperature"] = 0.into();
                                b["top_p"] = 1.into();
                                b["top_k"] = 0.into();
                            }
                        }
                    }
                    let start = Instant::now();
                    let (a, mut r) = worker
                        .request(&b)
                        .with_context(|| format!("{name} failed"))?;
                    let elapsed = start.elapsed().as_secs_f64();
                    let hash = digest(b.to_string());
                    let answer = answer_hash(&a);
                    let matched = out
                        .refs
                        .entry(hash.clone())
                        .or_insert_with(|| answer.clone())
                        == &answer;
                    let passed = if o.requests.is_some() {
                        None
                    } else {
                        cases::grade(&o, name, &a)
                    };
                    if o.suite == Vocab {
                        ensure!(
                            r["mtp"]["vocab_policy"] == *mode,
                            "vocabulary policy mismatch"
                        )
                    }
                    if o.suite == Placement {
                        ensure!(
                            number(&r, "gpu_experts")? == mode.parse::<u64>()?,
                            "expert placement changed"
                        )
                    }
                    if matches!(o.suite, Dflash | Depth | History) {
                        ensure!(matched, "greedy output mismatch for {name} in {mode}")
                    }
                    if o.suite == History {
                        ensure!(
                            r["cached"] == 0 && r["expert_history_seeded"] == (mode == "seeded"),
                            "history was not applied as requested"
                        )
                    }
                    if o.requests.is_none() && o.opencode.is_none() {
                        ensure!(
                            r["thinking"] == (b["reasoning_effort"] == "high")
                                && r["greedy"] == (b["temperature"] == 0),
                            "worker sampling changed"
                        );
                    }
                    let fallback = (mode == "dflash2" && r["greedy"] == false)
                        || (mode.starts_with("ngram") && r["images"].as_u64().unwrap_or(0) > 0);
                    check_mode(mode, &r, fallback)?;
                    let meta = json!({"case":name,"load_s":load_s,"mode":mode,"run":run,"seed":b["seed"],"input_hash":hash,"output_hash":answer,
                    "matches_first":matched,"passed":passed,"finish":a.finish,"reasoning_chars":a.reasoning.chars().count(),
                    "visible_chars":a.content.trim().chars().count(),"client_s":elapsed,"first_answer_s":a.visible_s,"effort":b["reasoning_effort"]});
                    r.as_object_mut()
                        .unwrap()
                        .extend(meta.as_object().unwrap().clone());
                    if o.suite == Depth {
                        r["depth"] = match mode.as_str() {
                            "plain" => 0,
                            "mtp1" => 1,
                            _ => 2,
                        }
                        .into();
                        r["split"] = cases::split(name);
                    }
                    eprintln!(
                        "  {name}  {} tokens  {} tokens/s",
                        r["generated"], r["decode_tps"]
                    );
                    out.emit(r)?;
                }
            }
        }
        if panel.chunks(batch).len() % 2 == 1 {
            modes.reverse()
        }
    }
    Ok(())
}
