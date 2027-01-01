use super::*;

// Same kernel, payload order and total bytes in each window. Only the
// fence spacing changes. Tiny reads approximate the fixed HIP cost.
#[test]
#[ignore = "requires native gfx1201, no model"]
fn device_read_fence_costs() -> Result<()> {
    let mut gpu = Gpu::open()?;
    let src = gpu.alloc(4 * MAX_BYTES)?;
    let sink = gpu.alloc(SINK)?;
    let mut seed = 173u32;
    let mut data = vec![0u32; MAX_BYTES / 4];
    for i in 0..4 {
        for word in &mut data {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *word = seed;
        }
        src.part(i * MAX_BYTES, MAX_BYTES).upload(&data)?;
    }
    drop(data);
    gpu.sync()?;
    let intervals = [1, 4, 16];
    // Match the startup routine separately, including its one warmup.
    for pass in 0..3 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let mut samples = Vec::new();
        for i in 0..6 {
            samples.push(measure(
                &gpu,
                src.part(i % 4 * MAX_BYTES, MAX_BYTES),
                sink,
                1,
            )?);
        }
        println!("STARTUP {}", json!({"pass":pass,"gb_s":samples}));
    }
    for bytes in [TILE, 32 << 20, MAX_BYTES] {
        for round in 0..12 {
            for i in 0..intervals.len() {
                let interval = intervals[(i + round) % intervals.len()];
                let mut enqueue = std::time::Duration::ZERO;
                let start = Instant::now();
                for j in 0..16 {
                    let input = src.part(j % 4 * MAX_BYTES, bytes);
                    let launched = Instant::now();
                    launch!(gpu, c"weight_read_probe", bytes / TILE, 256, input, sink);
                    enqueue += launched.elapsed();
                    if (j + 1) % interval == 0 {
                        gpu.sync()?;
                    }
                }
                let elapsed = start.elapsed();
                println!(
                    "FENCE {}",
                    json!({"bytes":bytes,"interval":interval,"round":round,
                        "submit_us":enqueue.as_secs_f64()*1e6/16.,
                        "sweep_us":elapsed.as_secs_f64()*1e6/16.,
                        "gb_s":(bytes*16) as f64/elapsed.as_nanos().max(1) as f64})
                );
            }
        }
    }
    Ok(())
}

#[test]
fn transfer_rate_range_and_unresolved_timer() {
    let rates = transfer_rates(120, [6, 12, 3]);
    assert_eq!(rates["min_gb_s"], 10.);
    assert_eq!(rates["median_gb_s"], 20.);
    assert_eq!(rates["max_gb_s"], 40.);
    let missing = transfer_rates(120, [6, 0, 3]);
    assert_eq!(missing["status"], "unknown");
    assert!(missing.get("median_gb_s").is_none());
}

#[test]
fn head_ratio_excludes_mapped_control() {
    let rates = BTreeMap::from([
        ("target_head", 210.),
        ("scratch", 420.),
        ("mapped_host", 900.),
    ]);
    let probe = Probe::from_rates(&rates, &[]);
    assert!(probe.slow_regions.is_empty());
    assert_eq!(probe.head_ratio, Some(0.5));
    assert_eq!(probe.mapped_gb_s, Some(900.));
    // A 256-row tile has a scratch span below the cache size.
    let probe = Probe::from_rates(&rates, &["scratch"]);
    assert_eq!(probe.head_ratio, Some(1.));
    let spilled = BTreeMap::from([("target_head", 25.), ("scratch", 700.)]);
    let probe = Probe::from_rates(&spilled, &["scratch"]);
    assert_eq!(probe.slow_regions, ["target_head"]);
}

#[test]
fn optional_read_floor_checks_every_device_region() {
    let mut rates = BTreeMap::from([
        ("target_head", 400.),
        ("draft_up", 439.),
        ("mapped_host", 24.),
    ]);
    assert!(Probe::from_rates(&rates, &[]).require(400).is_ok());
    rates.insert("draft_down", 399.99);
    assert!(Probe::from_rates(&rates, &[]).require(400).is_err());
    assert!(Probe::default().require(400).is_err());
    assert!(Probe::default().require(0).is_ok());
}

#[test]
fn detects_slow_regions_in_either_allocation_order() {
    let slow_regions =
        |rates: &BTreeMap<&'static str, f64>| Probe::from_rates(rates, &[]).slow_regions;
    let mut rates = BTreeMap::from([
        ("target_head", 561.),
        ("scratch", 576.),
        ("draft_gate", 521.),
        ("mapped_host", 26.),
    ]);
    assert!(slow_regions(&rates).is_empty());
    rates.insert("draft_gate", 28.);
    assert_eq!(slow_regions(&rates), ["draft_gate"]);
    rates.insert("draft_gate", 542.);
    rates.insert("scratch", 28.);
    assert_eq!(slow_regions(&rates), ["scratch"]);
    rates.remove("draft_gate");
    rates.remove("mapped_host");
    assert_eq!(slow_regions(&rates), ["scratch"]);
}
