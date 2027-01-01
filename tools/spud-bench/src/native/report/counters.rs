use super::*;
pub(super) fn counters(r: &mut Value, group: &mut Value) -> Result<()> {
    let mode = group["speculation"].as_str().unwrap_or("").to_owned();
    let flash = mode == "dflash2";
    let lookup = matches!(mode.as_str(), "ngram" | "ngram-5");
    if group["configured_depth"] == "dflash2" {
        ensure!(
            r["mtp"].is_null()
                && group["greedy"].is_boolean()
                && mode
                    == if group["greedy"] == true {
                        "dflash2"
                    } else {
                        "off"
                    },
            "invalid verifier"
        );
    }
    ensure!(
        flash == r["dflash2"].is_object()
            && (flash || r["dflash2"].is_null())
            && lookup == r["ngram"].is_object()
            && (lookup || r["ngram"].is_null()),
        "unexpected draft counters"
    );
    if lookup || flash || mode.contains('+') {
        ensure!(group["configured_depth"] == mode, "depth changed")
    }
    let m = r[if lookup {
        "ngram"
    } else if flash {
        "dflash2"
    } else {
        "mtp"
    }]
    .clone();
    if m.is_null() {
        ensure!(!mode.contains('+'), "missing combined counters");
        return Ok(());
    }
    ensure!(m.is_object(), "invalid draft");
    for k in DRAFT {
        r[k] = m[k].clone()
    }
    for k in ["proposed", "verified_rows"] {
        r[k] = m[k].clone()
    }
    if lookup {
        r["draft_s"] = m["lookup_s"].clone();
    }
    let policy = group["vocab_policy"].as_str().unwrap_or("");
    if VOCAB.iter().any(|k| !m[*k].is_null())
        || matches!(policy, "adaptive" | "adaptive-two" | "hk" | "hybrid")
    {
        for k in VOCAB {
            r[k] = number(&m, k)?.into();
        }
        let mut steps = 0u128;
        for name in ["shortlist", "hk", "hybrid", "full"] {
            let n = number(&m, &format!("{name}_steps"))?;
            ensure!(
                n == 0
                    || name == policy
                    || (policy == "adaptive" && name != "hybrid")
                    || (policy == "adaptive-two" && matches!(name, "shortlist" | "full")),
                "unexpected vocabulary"
            );
            steps += n as u128;
        }
        let a = number(&m, "outside_hk")?;
        let b = number(&m, "outside_shortlist")?;
        ensure!(
            steps == number(&m, "draft_steps")? as u128
                && a.max(b) <= number(&m, "observed_tokens")?
                && number(&m, "outside_hybrid")? <= a.min(b)
                && (policy.starts_with("adaptive") || m["vocab_switches"] == 0),
            "invalid vocabulary counts"
        );
    }
    let bins = &m[if flash { "accepted_prefix" } else { "accepted" }];
    if bins.is_null() && !flash && !lookup && !mode.contains('+') {
        return Ok(());
    }
    let bins: Vec<u64> = serde_json::from_value(bins.clone())?;
    let width = if flash {
        7
    } else if mode.contains('5') {
        5
    } else {
        2
    };
    ensure!(
        bins.len() == width + 1 && bins.iter().all(|&v| v < u64::MAX / 128),
        "invalid histogram"
    );
    let rounds = bins.iter().sum::<u64>();
    let hits = bins
        .iter()
        .enumerate()
        .map(|(i, v)| i as u64 * v)
        .sum::<u64>();
    let proposed = number(&m, "proposed")?;
    ensure!(
        hits <= proposed && proposed < u64::MAX / 16,
        "invalid proposals"
    );
    r["accepted_prefix"] = json!(bins);
    r["accepted"] = hits.into();
    r["rounds"] = rounds.into();
    if flash {
        let w = if m.get("width").is_none() {
            3
        } else {
            number(&m, "width")?
        };
        let passes = number(&m, "verify_passes")?;
        let rows = number(&m, "verified_rows")?;
        ensure!(
            matches!(w, 3 | 8)
                && m["rounds"] == rounds
                && m["accepted"] == hits
                && proposed <= rounds * 7
                && (rounds..=8u64.div_ceil(w) * rounds).contains(&passes)
                && rows >= passes.max(hits).max(number(r, "generated")? - 1)
                && rows <= w.saturating_mul(passes)
                && rows <= rounds + proposed,
            "invalid DFlash2 counters"
        );
        group["verify_width"] = w.into();
        r["verify_passes"] = passes.into();
        return Ok(());
    }
    let plain = if lookup {
        number(&m, "plain_steps")?
    } else {
        0
    };
    if lookup {
        ensure!(
            number(&m, "verified_rows")? as u128
                == plain as u128 + rounds as u128 + proposed as u128,
            "invalid prompt lookup"
        );
        r["plain_steps"] = plain.into();
    }
    r["verify_passes"] = rounds.checked_add(plain).context("excess passes")?.into();
    if lookup || !m["first_proposed"].is_null() || mode.contains('+') {
        let first = if lookup {
            rounds
        } else {
            number(&m, "first_proposed")?
        };
        let second = m["second_proposed"]
            .as_u64()
            .unwrap_or(proposed.saturating_sub(first));
        let first_hits = rounds - bins[0];
        let second_hits = first_hits - bins[1];
        ensure!(
            second_hits <= second
                && second <= first
                && first <= rounds
                && first_hits <= first
                && first + second <= proposed
                && proposed <= first + (width as u64 - 1) * second,
            "invalid positions"
        );
        r["first"] = first.into();
        r["second"] = second.into();
        r["first_hits"] = first_hits.into();
        r["second_hits"] = second_hits.into();
        if !m["second_tested"].is_null() || mode.contains('+') {
            let tested = number(&m, "second_tested")?;
            ensure!(
                (second_hits..=second.min(first_hits)).contains(&tested),
                "invalid second test"
            );
            r["second_tested"] = tested.into();
            if mode.contains('+') {
                let matches = number(&m, "ngram_matches")?;
                let p = number(&m, "ngram_proposed")?;
                let t = number(&m, "ngram_tested")?;
                let a = number(&m, "ngram_accepted")?;
                ensure!(
                    a <= t
                        && t <= p
                        && matches <= first
                        && p <= matches * (width as u64 - 1)
                        && t <= tested * (width as u64 - 1)
                        && a <= hits - first_hits,
                    "invalid combined counts"
                );
                for k in [
                    "ngram_matches",
                    "ngram_proposed",
                    "ngram_tested",
                    "ngram_accepted",
                ] {
                    r[k] = m[k].clone();
                }
            }
        }
    }
    Ok(())
}
