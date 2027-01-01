//! Grouped and mapped expert decode.
use super::*;
use crate::resident::operators::mix::{Mix, Order, Sink};

#[test]
#[ignore = "requires native gfx1201"]
fn device_grouped_decode() -> Result<()> {
    grouped_decode(false, false, ExpertLayout::REFERENCE)
}

#[test]
#[ignore = "native gfx1201 zero-copy decode probe"]
fn measure_mapped_experts() -> Result<()> {
    grouped_decode(true, false, ExpertLayout::REFERENCE)
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_routed_decode() -> Result<()> {
    for (gate, down) in [
        (IQ4_XS, Q4_K),
        (IQ3_S, Q4_K),
        (Q4_K, Q5_K),
        (Q4_K, Q6_K),
        (Q5_K, Q6_K),
        (Q5_K, Q5_K),
        (Q6_K, Q6_K),
        (Q8_K, Q8_K),
        (Q8_0, Q8_0),
        (IQ3_XXS, IQ3_S),
        (IQ3_S, IQ4_XS),
        (IQ2_S, IQ3_XXS),
        (IQ2_XXS, Q3_K),
        #[cfg(feature = "matrix-trial")]
        (IQ2_XS, IQ4_NL),
        #[cfg(feature = "matrix-trial")]
        (IQ4_NL, Q2_K),
        #[cfg(feature = "matrix-trial")]
        (MXFP4, NVFP4),
        #[cfg(feature = "matrix-trial")]
        (Q3_K, IQ2_XS),
        #[cfg(feature = "matrix-trial")]
        (NVFP4, IQ2_XXS),
        #[cfg(feature = "matrix-trial")]
        (Q2_K, IQ2_S),
    ] {
        grouped_decode(false, true, ExpertLayout::new(gate, gate, down)?)?;
    }
    Ok(())
}

fn grouped_decode(mapped: bool, routing: bool, layout: ExpertLayout) -> Result<()> {
    // The GPU drains before the mapped host tables drop, including on errors.
    let mut owners = Vec::new();
    let mut g = Gpu::open()?;
    g.quant = Some(g.alloc(10 << 20)?);
    let mut matrix = |enc: Encoding, n: usize, seed: usize| -> Result<Span> {
        let (k, bytes) = enc.block();
        let mut data = vec![0; n * 2048 * 512 / k * bytes];
        for (j, b) in data.chunks_exact_mut(bytes).enumerate() {
            for (i, v) in b.iter_mut().enumerate() {
                *v = (seed * 17 + j * 71 + i * 43 + j / 4096) as u8;
            }
            b[1] = 0x0c;
            if enc == Q8_K {
                b[..4].copy_from_slice(&0.00025f32.to_le_bytes())
            }
            if matches!(enc, Q4_K | Q5_K) {
                b[3] = 0x10;
            }
            if enc == Q6_K {
                b[209] = 0x0c;
            }
            if enc == Q2_K {
                b[81] = 0x0c;
                b[83] = 0x0c;
            } else if enc == MXFP4 {
                b[0] = 120 + (j % 3) as u8;
            } else if enc == NVFP4 {
                b[..4].fill(18 + (j % 8) as u8);
            }
            if enc == Q3_K {
                b[109] = 0x0c;
            }
        }
        let w = g.alloc(data.len())?;
        w.upload(&data)?;
        Ok(w)
    };
    let shared_types = if layout.gate == layout.down {
        [layout.gate; 3]
    } else {
        [Q8_0; 3]
    };
    let shared = [
        matrix(shared_types[0], 1, 0)?,
        matrix(shared_types[1], 1, 1)?,
        matrix(shared_types[2], 1, 2)?,
    ];
    let routed = [
        matrix(layout.gate, 64, 3)?,
        matrix(layout.gate, 64, 4)?,
        matrix(layout.down, 64, 5)?,
    ];
    // Radiance core/place/mover.h keeps non-resident experts in a
    // fixed-stride mapped pool. Isolate reads through the same MMVQ
    // kernels and operands before considering an engine-wide change.
    let mut trial = routed;
    if mapped || routing {
        for weights in &mut trial {
            let (mut host, device) = crate::resident::Exchange::map(weights.size() / 4)?;
            weights.read(host.bytes())?;
            owners.push(host);
            *weights = device;
        }
    }
    let input = g.alloc(2048 * 4)?;
    input.upload(
        &(0..2048)
            .map(|i| ((i * 53 % 255) as f32 - 127.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let out = g.alloc(9 * 2048 * 4)?;
    let sx = out.floats(0, 2048);
    let rx = out.floats(2048, 8 * 2048);
    let work = g.alloc(8 * 1028 * 4)?;
    // No packed row or gate may survive from the run before.
    let workspace = g.quant.unwrap();
    let wipe = || workspace.clear().and_then(|()| work.clear());
    if routing {
        let slots = g.alloc(256)?;
        let scores = g.alloc(256 * 4)?;
        let routes = g.alloc(16 * 4)?;
        let status = g.alloc(12)?;
        let weights = DeviceExperts {
            layout,
            tables: None,
            window_cache: None,
            shared,
            shared_types,
            vram: routed,
            mapped: trial,
            slots,
            first: 64,
        };
        // Shared, singleton, pair, triple and four-way runs. Ranks change between
        // rows and the same matrix can have different input vectors.
        let table = g.alloc(3 * 64 * 8)?;
        let mut addresses = Vec::new();
        for m in trial {
            let stride = m.size() / 64;
            for i in 0..64 {
                addresses.push(u64::from(m.part(i * stride, stride)));
            }
        }
        table.upload(&addresses)?;
        let loan = DeviceExperts {
            tables: Some(std::array::from_fn(|m| table.part(m * 64 * 8, 64 * 8))),
            ..weights
        };
        let batch = g.alloc(8 * 2048 * 4)?;
        batch.upload(
            &(0..8 * 2048)
                .map(|i| ((i * 31 % 217) as f32 - 98.) / 128.)
                .collect::<Vec<_>>(),
        )?;
        let order = g.alloc(8 * 16 * 4)?;
        let mut ids = [0u32; 128];
        ids[..8].copy_from_slice(&[63, 0, 2, 3, 4, 5, 6, 7]);
        ids[16..24].copy_from_slice(&[8, 9, 63, 11, 12, 13, 5, 6]);
        ids[32..40].copy_from_slice(&[7, 11, 13, 42, 45, 63, 2, 55]);
        ids[48..56].copy_from_slice(&[0, 7, 11, 39, 52, 54, 22, 63]);
        ids.copy_within(..64, 64);
        order.upload(&ids)?;
        let results = g.alloc(8 * out.size())?;
        let mut serial = vec![0u32; 8 * 9 * 2048];
        for (i, row) in serial.chunks_mut(9 * 2048).enumerate() {
            wipe()?;
            let q = pack(&g, batch.floats(i * 2048, 2048), 2048, 2048, 1, 0, None)?;
            loan.run(&g, order.floats(16 * i, 16), q, out)?;
            out.read(row)?;
        }
        ensure!(
            serial
                .as_chunks::<2048>()
                .0
                .iter()
                .all(|row| row.iter().any(|v| v << 1 != 0)),
            "empty expert row"
        );
        for width in 2..=8 {
            wipe()?;
            let q = pack(&g, batch, 2048, 2048, width, 0, None)?;
            results.clear()?;
            loan.run(&g, order.floats(0, 16 * width), q, results)?;
            let mut actual = vec![0u32; width * 9 * 2048];
            results.read(&mut actual)?;
            ensure!(
                actual == serial[..actual.len()],
                "grouped route output mismatch"
            );
        }
        if loan.cache_kernels(&g).is_some() {
            let strides = layout.strides();
            let bytes: usize = strides.iter().sum();
            let pool = g.alloc(4 * bytes)?;
            let tags = g.alloc(4 * 16)?;
            let mut words = Vec::new();
            for i in 0..4 {
                words.extend([u64::from(pool.part(i * bytes, bytes)), u64::MAX]);
            }
            tags.upload(&words)?;
            let empty = words.clone();
            let cached = DeviceExperts {
                window_cache: Some(tags),
                first: 0,
                ..loan
            };
            // Exercise an undersized single-row cache, including more
            // distinct misses than free ways and hits at late ranks.
            #[cfg(feature = "matrix-trial")]
            if g.policy.matrix.recent && g.policy.matrix.read_ways != 0 {
                let stats = g.alloc(12)?;
                let mut shadow = [(u32::MAX, u32::MAX); 4];
                for start in [0, 0, 1, 2, 3, 0, 3, 2, 1, 0] {
                    let ranks = &ids[start * 16..start * 16 + 8];
                    let mut free = Vec::new();
                    for (index, (key, age)) in shadow.iter_mut().enumerate() {
                        if ranks.contains(key) {
                            *age = 0;
                        } else {
                            free.push((std::cmp::Reverse(*age), index));
                            *age = age.saturating_add(1);
                        }
                    }
                    let hits = 4 - free.len();
                    let fills = free.len();
                    free.sort_unstable();
                    let previous = shadow;
                    let misses = ranks
                        .iter()
                        .filter(|&&k| !previous.iter().any(|x| x.0 == k));
                    for ((_, index), &id) in free.into_iter().zip(misses) {
                        shadow[index] = (id, 0);
                    }
                    wipe()?;
                    stats.clear()?;
                    let q = pack(&g, batch.floats(start * 2048, 2048), 2048, 2048, 1, 0, None)?;
                    cached.run_tracked(
                        &g,
                        order.floats(start * 16, 16),
                        q,
                        results,
                        Some(stats),
                    )?;
                    let mut actual = vec![0u32; 9 * 2048];
                    results.floats(0, actual.len()).read(&mut actual)?;
                    ensure!(actual == serial[start * 9 * 2048..(start + 1) * 9 * 2048]);
                    let mut counters = [0u8; 12];
                    stats.read(&mut counters)?;
                    ensure!(counters[2] == hits as u8 && counters[3] == fills as u8);
                    let mut observed = [0u32; 16];
                    tags.read(&mut observed)?;
                    for (row, expected) in observed.as_chunks::<4>().0.iter().zip(shadow) {
                        ensure!(
                            (row[2], row[3]) == expected,
                            "cache metadata drift at {start}"
                        );
                    }
                }
                tags.upload(&empty)?;
                eprintln!("Single-row recency and eviction matched the host");
            }
            #[cfg(feature = "matrix-trial")]
            if matches!(layout.gate, IQ4_XS | Q4_K | Q5_K | Q6_K) {
                // Fill the upper bank first, then force eviction in both
                // banks. Compare actual three-projection results, including
                // hits shared between rows, with serial uncached routes.
                let saved = (g.policy.matrix.verify.lru, g.policy.matrix.read_ways);
                // A single row uses the plain path, even in an MTP run.
                g.policy.matrix.read_ways = 32;
                g.policy.matrix.verify.lru = true;
                let space = g.alloc(64 * bytes)?;
                let meta = g.alloc(66 * 16)?;
                let stats = g.alloc(4 * 12)?;
                for cap in [33, 48, 64] {
                    let mut init = vec![0x123456789abcdef0u64; 132];
                    for i in 0..cap {
                        init[2 + 2 * i] = u64::from(space.part(i * bytes, bytes));
                        init[3 + 2 * i] = if i < 32 { 64 + i as u64 } else { u64::MAX };
                    }
                    meta.upload(&init)?;
                    let wide = DeviceExperts {
                        window_cache: Some(meta.part(16, cap * 16)),
                        first: 0,
                        ..loan
                    };
                    for width in [1, 2, 3, 4, 4] {
                        wipe()?;
                        stats.clear()?;
                        let q = pack(&g, batch, 2048, 2048, width, 0, None)?;
                        results.clear()?;
                        wide.run_tracked(
                            &g,
                            order.floats(0, width * 16),
                            q,
                            results,
                            Some(stats.part(0, width * 12)),
                        )?;
                        let mut actual = vec![0u32; width * 9 * 2048];
                        results.read(&mut actual)?;
                        ensure!(
                            actual == serial[..actual.len()],
                            "wide cache {cap} mismatch at width {width}"
                        );
                        let mut tags = vec![0u64; 132];
                        meta.read(&mut tags)?;
                        ensure!(
                            tags[..2] == init[..2] && tags[2 + cap * 2..] == init[2 + cap * 2..]
                        );
                        ensure!(tags[67] as u32 == 63, "lost upper hit");
                        for i in 0..cap {
                            ensure!(tags[2 + 2 * i] == init[2 + 2 * i]);
                        }
                        let mut status = [0u32; 12];
                        stats.read(&mut status)?;
                        if width == 1 {
                            ensure!(status[0] & 255 == 8);
                        } else {
                            ensure!(status[0] & 255 == 0);
                        }
                    }
                }
                (g.policy.matrix.verify.lru, g.policy.matrix.read_ways) = saved;
            }
            // Three entries survive the changed ranks. A late hit must be
            // protected from an earlier miss in the same wave.
            for (start, width, hits, fills) in
                [(0, 4, 0, 4), (0, 4, 4, 0), (2, 2, 3, 1), (2, 2, 4, 0)]
            {
                let stats = g.alloc(width * 12)?;
                stats.upload(&vec![0u32; width * 3])?;
                wipe()?;
                let q = pack(
                    &g,
                    batch.floats(start * 2048, width * 2048),
                    2048,
                    2048,
                    width,
                    0,
                    None,
                )?;
                results.clear()?;
                cached.run_tracked(
                    &g,
                    order.floats(start * 16, width * 16),
                    q,
                    results,
                    Some(stats),
                )?;
                let mut actual = vec![0u32; width * 9 * 2048];
                results.read(&mut actual)?;
                ensure!(
                    actual == serial[start * 9 * 2048..(start + width) * 9 * 2048],
                    "cache output mismatch at {start} with {hits} hits"
                );
                let mut rows = vec![0u8; width * 12];
                stats.read(&mut rows)?;
                let mut counts = (0, 0);
                for row in rows.as_chunks::<12>().0 {
                    ensure!(row[0] as u32 == row[1].count_ones());
                    counts.0 += row[2];
                    counts.1 += row[3];
                }
                ensure!(
                    counts == (hits, fills),
                    "unexpected cache counts {counts:?}"
                );
                tags.read(&mut words)?;
                for (i, entry) in words.as_chunks::<2>().0.iter().enumerate() {
                    let id = entry[1] as u32 as usize;
                    ensure!(id < 64);
                    let mut off = i * bytes;
                    for (src, len) in routed.into_iter().zip(strides) {
                        let mut reference = vec![0u32; len / 4];
                        let mut copy = vec![0u32; len / 4];
                        src.part(id * len, len).read(&mut reference)?;
                        pool.part(off, len).read(&mut copy)?;
                        ensure!(reference == copy, "cached matrix mismatch");
                        off += len;
                    }
                }
            }
            // Two rows, three ways. Slot 63 in row two must survive every
            // window. Sparse misses should fill both remaining ways before
            // evicting either, then wrap past the protected slot.
            if layout.gate == IQ4_XS {
                tags.upload(&empty)?;
                let sparse = DeviceExperts {
                    window_cache: Some(tags.part(0, 3 * 16)),
                    first: 60,
                    ..loan
                };
                let routes = g.alloc(32 * 4)?;
                let stats = g.alloc(2 * 12)?;
                let mut pair = ids[..32].to_vec();
                let mut second = vec![0u32; 9 * 2048];
                let protected = (2, 0);
                #[cfg(feature = "matrix-trial")]
                let protected = if g.policy.matrix.verify.lru {
                    (1, 1)
                } else {
                    protected
                };
                for (id, hits, fills) in [
                    (63, 0, 1),
                    (62, 1, 1),
                    (61, 1, 1),
                    (62, 2, 0),
                    (60, 1, 1),
                    (61, protected.0, protected.1),
                    (62, 1, 1),
                    (60, protected.0, protected.1),
                ] {
                    pair[0] = id;
                    routes.upload(&pair)?;
                    stats.clear()?;
                    let q = pack(&g, batch, 2048, 2048, 2, 0, None)?;
                    sparse.run_tracked(&g, routes, q, results, Some(stats))?;
                    let mut rows = [0u8; 24];
                    stats.read(&mut rows)?;
                    let counts = (rows[2] + rows[14], rows[3] + rows[15]);
                    ensure!(counts == (hits, fills), "slot {id} cache counts {counts:?}");
                    results.floats(9 * 2048, 9 * 2048).read(&mut second)?;
                    ensure!(
                        second == serial[9 * 2048..18 * 2048],
                        "protected row mismatch after slot {id}"
                    );
                }
            }
        }
        #[cfg(feature = "matrix-trial")]
        if std::env::var_os("SPUD_BENCH_CACHE_WINDOWS").is_some()
            && matches!(
                (layout.gate, layout.down),
                (Q4_K, Q5_K) | (Q5_K, Q6_K) | (Q6_K, Q6_K)
            )
        {
            // Empty sets measure mapped mirror + math. A primed 32-way set
            // holds every distinct route and exercises the resident reader.
            crate::resident::gpu::VerifyCosts::install(&mut g, 1)?;
            let stride: usize = layout.strides().iter().sum();
            let pool = g.alloc(32 * stride)?;
            let tags = g.alloc(32 * 16)?;
            let blank: Vec<_> = (0..32)
                .flat_map(|i| [u64::from(pool.part(i * stride, stride)), u64::MAX])
                .collect();
            let set = DeviceExperts {
                window_cache: Some(tags),
                first: 0,
                ..loan
            };
            let saved = (g.policy.matrix.verify.q5, g.policy.matrix.verify.q6);
            for width in [3, 4] {
                let stats = g.alloc(width * 12)?;
                let mut actual = vec![0u32; width * 9 * 2048];
                for warm in [false, true] {
                    tags.upload(&blank)?;
                    for pair in 0..=8 {
                        for fast in [pair % 2 == 1, pair % 2 == 0] {
                            g.policy.matrix.verify.q5 = fast;
                            g.policy.matrix.verify.q6 = fast;
                            if !warm {
                                tags.upload(&blank)?;
                            }
                            wipe()?;
                            stats.clear()?;
                            let q = pack(&g, batch, 2048, 2048, width, 0, None)?;
                            results.clear()?;
                            let probe = g.diagnostics.verify_costs.as_ref().unwrap();
                            probe.borrow_mut().begin(width);
                            set.run_tracked(
                                &g,
                                order.floats(0, width * 16),
                                q,
                                results,
                                Some(stats),
                            )?;
                            results.read(&mut actual)?;
                            ensure!(
                                actual == serial[..actual.len()],
                                "cached verification differs"
                            );
                            let us = probe.borrow_mut().finish_fixed()?;
                            if pair != 0 {
                                let mut status = vec![0u8; width * 12];
                                stats.read(&mut status)?;
                                let misses = status
                                    .as_chunks::<12>()
                                    .0
                                    .iter()
                                    .map(|r| usize::from(r[0]))
                                    .sum::<usize>();
                                ensure!((misses == 0) == warm);
                                eprintln!(
                                    "cache_window {}",
                                    serde_json::json!({
                                        "gate":format!("{:?}",layout.gate),"down":format!("{:?}",layout.down),
                                        "width":width,"warm":warm,"fast":fast,"pair":pair,
                                        "misses":misses,"us":us
                                    })
                                );
                            }
                        }
                    }
                }
            }
            (g.policy.matrix.verify.q5, g.policy.matrix.verify.q6) = saved;
        }
        if std::env::var_os("SPUD_BENCH_FIXED_ROUTES").is_some()
            && matches!(
                (layout.gate, layout.down),
                (IQ4_XS, Q4_K) | (Q4_K, Q5_K) | (Q5_K, Q6_K)
            )
        {
            crate::resident::gpu::VerifyCosts::install(&mut g, 1)?;
            // Rotate memory placement between samples. Keep the ranks,
            // matrices, activations and grouped kernel dispatch unchanged.
            let mut tiers = Vec::new();
            for (tier, limit) in [("vram", 0), ("mixed", 1), ("mapped", 4)] {
                let t = g.alloc(3 * 64 * 8)?;
                let mut ptrs = vec![];
                for m in 0..3 {
                    let stride = routed[m].size() / 64;
                    for id in 0..64 {
                        let src = if id % 4 < limit { trial[m] } else { routed[m] };
                        ptrs.push(u64::from(src.part(id * stride, stride)));
                    }
                }
                t.upload(&ptrs)?;
                tiers.push((
                    tier,
                    limit,
                    DeviceExperts {
                        tables: Some(std::array::from_fn(|m| t.part(m * 64 * 8, 64 * 8))),
                        ..weights
                    },
                ));
            }
            let probe = g.diagnostics.verify_costs.as_ref().unwrap();
            for width in [2, 4] {
                let mut actual = vec![0u32; width * 9 * 2048];
                let unique: std::collections::BTreeSet<_> = ids
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .take(width)
                    .flat_map(|row| row[..8].iter().copied())
                    .collect();
                for round in 0..=9 {
                    for (tier, limit, experts) in &tiers {
                        wipe()?;
                        let q = pack(&g, batch, 2048, 2048, width, 0, None)?;
                        results.clear()?;
                        probe.borrow_mut().begin(width);
                        experts.run(&g, order.floats(0, 16 * width), q, results)?;
                        results.read(&mut actual)?;
                        ensure!(
                            actual == serial[..actual.len()],
                            "fixed-route mismatch at {tier}"
                        );
                        let times = probe.borrow_mut().finish_fixed()?;
                        if round != 0 {
                            let mapped = unique
                                .iter()
                                .filter(|&&id| (id as usize) % 4 < *limit)
                                .count();
                            eprintln!(
                                "fixed_route {}",
                                serde_json::json!({
                                    "gate":format!("{:?}",layout.gate),"down":format!("{:?}",layout.down),
                                    "width":width,"tier":tier,"unique":unique.len(),"mapped":mapped,
                                    "sample":round,"kernels_us":times,
                                })
                            );
                        }
                    }
                    tiers.rotate_left(1);
                }
            }
            g.diagnostics.verify_costs = None;
        }
        // Exercise non-contiguous logical IDs, promoted slots and both
        // signs of zero. The first fixture is entirely in VRAM.
        let mut map: Vec<u8> = (0..=255).collect();
        let logical = [255, 7, 249, 88, 164, 233, 98, 223];
        let physical = [63, 1, 55, 15, 11, 47, 32, 3];
        for (id, slot) in logical.into_iter().zip(physical) {
            let src = map.iter().position(|&v| v == slot).unwrap();
            map.swap(id, src);
        }
        slots.upload(&map)?;
        let mut row = [-100f32; 256];
        for (id, v) in logical.into_iter().zip([3., 1., 1., -0., 0., 2., -1., 1.]) {
            row[id] = v;
        }
        scores.upload(&row)?;
        // Neither the IDs nor the status may survive from the router before.
        let stale = || -> Result<()> {
            routes.upload(&[0x4d4d_4d4du32; 16])?;
            status.upload(&[0x4d4d_4d4du32; 3])
        };
        let gate = g.alloc(4)?;
        let code = g.alloc(260 * 4)?;
        let streams = g.alloc(8192 * 4)?;
        let mapped_mix = g.alloc(16 * 4)?;
        gate.upload(&[0.375f32])?;
        code.floats(256, 4).upload(&[1f32, 0.5, 1.25, 0.75])?;
        let mut reference = vec![0f32; 9 * 2048];
        let mut actual = reference.clone();
        // Move the slab boundary across every selected physical ID.
        for (misses, first) in [64, 63, 55, 47, 32, 15, 11, 3, 0].into_iter().enumerate() {
            let mut w = weights;
            w.first = first;
            for (m, stride) in w.mapped.iter_mut().zip(layout.strides()) {
                *m = m.part(first * stride, (64 - first) * stride);
            }
            let mut expected = vec![];
            let mut mix = [0.; 16];
            crate::resident::moe::group_routes(
                &row,
                first,
                &mut expected,
                &mut mix,
                None,
                Some(&map.iter().copied().map(u16::from).collect::<Vec<_>>()),
            )?;
            let ids: [u32; 8] = std::array::from_fn(|i| expected[mix[i + 8] as usize]);
            out.clear()?;
            wipe()?;
            if layout == ExpertLayout::REFERENCE {
                decode_experts(&g, shared, routed, &ids, (input, None), sx, rx)?;
            } else {
                routes.upload(&ids)?;
                let q = pack(&g, input, 2048, 2048, 1, 0, None)?;
                loan.run(&g, routes, q, out)?;
                // Independent per-matrix MMVQ dispatch must produce the same routed rows.
                let mut via_table = vec![0u32; 8 * 2048];
                rx.read(&mut via_table)?;
                rx.clear()?;
                wipe()?;
                experts_for(&g, layout, routed, input, work, rx, Routes::Decode(&ids))?;
                let mut separate = vec![0u32; 8 * 2048];
                rx.read(&mut separate)?;
                ensure!(separate == via_table, "{layout:?} routed MMVQ mismatch");
            }
            out.read(&mut reference)?;
            out.clear()?;
            wipe()?;
            stale()?;
            DeviceExperts::select(Some(w), &g, scores, routes, status)?;
            let mut check = [0u32; 8];
            routes.read(&mut check)?;
            assert_eq!(check, ids);
            let mut host = [0u32];
            status.read(&mut host)?;
            assert_eq!(host[0], misses as u32);
            let mut winners = [0u8; 8];
            status.part(4, 8).read(&mut winners)?;
            assert_eq!(winners.map(|id| map[id as usize] as u32), ids);
            let mut coeff = [0f32; 8];
            routes.floats(8, 8).read(&mut coeff)?;
            assert!(crate::relative(&mix[..8], &coeff) <= 1e-5);
            let q = pack(&g, input, 2048, 2048, 1, 0, None)?;
            w.run(&g, routes, q, out)?;
            out.read(&mut actual)?;
            assert!(
                actual
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "misses={misses}"
            );
            // Same ordered FP32 weights and rows must give identical
            // residuals, independently of physical slot order.
            let mut order = [0.; 16];
            order[..8].copy_from_slice(&coeff);
            for (i, v) in order[8..].iter_mut().enumerate() {
                *v = i as f32;
            }
            mapped_mix.upload(&order)?;
            streams.clear()?;
            let sink = Sink::Streams(streams, (code.floats(256, 4), 260));
            let mix = Mix {
                rows: rx,
                far: None,
                order: Order::Placed,
                weights: (mapped_mix, 16),
                shared: Some((sx, 2048, gate)),
                n: 2048,
                top: 8,
            };
            mix.run(&g, 1, sink)?;
            let mut a = [0u32; 8192];
            streams.read(&mut a)?;
            streams.clear()?;
            Mix {
                rows: out.floats(2048, 8 * 2048),
                order: Order::Router { pitch: 9 },
                weights: (routes.floats(8, 8), 16),
                shared: Some((out, 9 * 2048, gate)),
                ..mix
            }
            .run(&g, 1, sink)?;
            let mut b = [0u32; 8192];
            streams.read(&mut b)?;
            assert!(a == b && a.iter().any(|v| v << 1 != 0));
        }
        // Ties at the cutoff, including signed zeros, must be broken
        // by logical ID before applying the permutation.
        for mut scores_row in [[1f32; 256], [-0.; 256]] {
            scores_row[255] = 0.;
            scores.upload(&scores_row)?;
            stale()?;
            DeviceExperts::select(Some(weights), &g, scores, routes, status)?;
            let mut ids = [0u32; 8];
            routes.read(&mut ids)?;
            let first = usize::from(scores_row[0].is_sign_negative());
            let expected: [u32; 8] = std::array::from_fn(|i| map[(i + 256 - first) % 256] as u32);
            assert_eq!(ids, expected);
            // The draft has no permutation. Its short status row must
            // report zero mapped routes even for expert 255.
            stale()?;
            DeviceExperts::select(None, &g, scores, routes, status.part(0, 4))?;
            routes.read(&mut ids)?;
            assert_eq!(
                ids,
                std::array::from_fn(|i| ((i + 256 - first) % 256) as u32)
            );
            let mut word = [1u32];
            status.read(&mut word)?;
            assert_eq!(word, [0]);
        }
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            row[200] = x;
            scores.upload(&row)?;
            stale()?;
            DeviceExperts::select(Some(weights), &g, scores, routes, status)?;
            let mut host = [0u32];
            status.read(&mut host)?;
            assert_eq!(host[0], u32::MAX);
            stale()?;
            DeviceExperts::select(None, &g, scores, routes, status.part(0, 4))?;
            status.read(&mut host)?;
            assert_eq!(host[0], u32::MAX);
            let mut ids = [0u32; 8];
            routes.read(&mut ids)?;
            assert_eq!(ids, std::array::from_fn(|i| i as u32));
        }
        return Ok(());
    }
    let step = |combined: bool, ids: &[u32]| -> Result<()> {
        if combined {
            return decode_experts(&g, shared, trial, ids, (input, None), sx, rx);
        }
        if mapped {
            return decode_experts(&g, shared, routed, ids, (input, None), sx, rx);
        }
        let gate = work.floats(0, 512);
        let up = work.floats(512, 512);
        for (i, dst) in [gate, up, sx].into_iter().enumerate() {
            let (x, k, r) = if i == 2 {
                g.launch(c"swiglu", 2, 256, &mut [gate.into(), up.into()])?;
                (gate, 512, 2048)
            } else {
                (input, 2048, 512)
            };
            let q = pack(&g, x, k, k, 1, 0, None)?;
            g.launch(
                c"mmvq_q8",
                r / 4,
                128,
                &mut [
                    shared[i].into(),
                    q.into(),
                    dst.into(),
                    u32::try_from(k)?.into(),
                    u32::try_from(r)?.into(),
                    crate::resident::gpu::Argument::U64(0),
                    0u32.into(),
                ],
            )?;
        }
        experts(&g, routed, input, work, rx, Routes::Decode(ids))
    };
    for n in 0..=8 {
        let ids = [1, 3, 11, 15, 32, 47, 55, 63];
        let mut reference = vec![0f32; (n + 1) * 2048];
        let mut actual = reference.clone();
        wipe()?;
        step(false, &ids[..n])?;
        out.read(&mut reference)?;
        out.clear()?;
        wipe()?;
        step(true, &ids[..n])?;
        out.read(&mut actual)?;
        assert!(
            actual
                .as_chunks::<2048>()
                .0
                .iter()
                .all(|row| row.iter().any(|v| *v != 0.))
        );
        assert!(
            reference
                .iter()
                .zip(actual)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
            "routes={n}"
        );
    }
    let sizes: &[usize] = if mapped { &[1, 2, 3, 5, 8] } else { &[1, 4, 8] };
    for &n in sizes {
        let mut samples = [vec![], vec![]];
        for i in 0..12 {
            let mode = (i + i / 2) % 2;
            g.sync()?;
            let start = std::time::Instant::now();
            for j in 0..256 {
                let ids: [u32; 8] = std::array::from_fn(|p| {
                    if mapped {
                        ((j * 13 + p * 9) % 64) as u32
                    } else {
                        (8 * p + (j + p) % 8) as u32
                    }
                });
                step(mode == 1, &ids[..n])?;
            }
            g.sync()?;
            samples[mode].push(start.elapsed().as_secs_f64() * 1e6 / 256.);
        }
        let label = if mapped {
            "device/mapped"
        } else {
            "separate/grouped"
        };
        eprintln!("decode experts routes={n} {label} us={samples:?}");
    }
    Ok(())
}

#[test]
#[ignore = "native gfx1201 window throughput and bitwise checks"]
fn device_window_q8_widths() -> Result<()> {
    use std::time::Instant;
    let mut g = Gpu::open()?;
    let nmax = 4usize;
    let x = g.alloc(8192 * nmax * 4)?;
    x.upload(
        &(0..8192 * nmax)
            .map(|i| ((i * 19 % 101) as f32 - 50.) / 43.)
            .collect::<Vec<_>>(),
    )?;
    g.quant = Some(g.alloc(8192 * (nmax + 64) * 36 / 32)?);
    let weights = g.alloc(144 << 20)?;
    let y = g.alloc(12288 * nmax * 4)?;
    let mut raw = vec![0u8; 34 * 8192];
    for (i, b) in raw.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        for (j, v) in b.iter_mut().enumerate() {
            *v = (i * 83 + j * 41 + i / 256 * 47) as u8;
        }
        b[1] = 0x24;
    }
    weights.upload(&raw.repeat(weights.size() / raw.len()))?;
    for (k, r, candidate) in [
        (8192usize, 260usize, c"window_q8_hc_down"),
        (8192, 256, c"window_q8_hc_down"),
        (256, 8192, c"window_q8_hc_up"),
        #[cfg(feature = "dflash-eval")]
        (2048, 512, c"window_q8_k2048"),
        #[cfg(feature = "dflash-eval")]
        (2048, 2048, c"window_q8_k2048"),
        #[cfg(feature = "dflash-eval")]
        (2048, 8192, c"window_q8_k2048"),
        #[cfg(feature = "dflash-eval")]
        (2048, 12288, c"window_q8_k2048"),
        #[cfg(feature = "dflash-eval")]
        (4096, 2048, c"window_q8_k4096"),
    ] {
        let bytes = r * k * 34 / 32;
        let slots = (weights.size() - raw.len()) / bytes;
        let q = pack(&g, x, k, k, nmax, 0, None)?;
        for n in [2usize, 3, 4] {
            let run = |threads: usize, i: usize| {
                let w = weights.part((i % slots) * bytes, bytes);
                if threads == 0 {
                    g.launch(
                        c"window_q8",
                        r / 4,
                        128,
                        &mut [
                            w.into(),
                            q.into(),
                            y.into(),
                            u32::try_from(k)?.into(),
                            u32::try_from(r)?.into(),
                            u32::try_from(n)?.into(),
                        ],
                    )
                } else {
                    g.launch(
                        candidate,
                        r / (threads / 32),
                        threads,
                        &mut [
                            w.into(),
                            q.into(),
                            y.into(),
                            u32::try_from(r)?.into(),
                            u32::try_from(n)?.into(),
                        ],
                    )
                }
            };
            let choices = [0, 32, 64, 128];
            let mut reference = vec![0u32; r * nmax];
            y.clear()?;
            g.grid(
                c"mmvq_q8",
                "mmvq",
                [r / 4, n],
                128,
                &mut [
                    weights.into(),
                    q.into(),
                    y.into(),
                    u32::try_from(k)?.into(),
                    u32::try_from(r)?.into(),
                    crate::resident::gpu::Argument::U64(0),
                    0u32.into(),
                ],
            )?;
            y.read(&mut reference)?;
            ensure!(reference.iter().all(|v| f32::from_bits(*v).is_finite()));
            for threads in choices {
                y.clear()?;
                run(threads, 0)?;
                let mut actual = vec![0u32; reference.len()];
                y.read(&mut actual)?;
                ensure!(
                    actual == reference,
                    "mismatch {candidate:?} {n}x{k}x{r} {threads}"
                );
            }
            let reps = slots.max(32);
            let mut times = [vec![], vec![], vec![], vec![]];
            for i in 0..7 {
                for j in 0..choices.len() {
                    let idx = (i + j) % choices.len();
                    g.sync()?;
                    let start = Instant::now();
                    for t in 0..reps {
                        run(choices[idx], t)?;
                    }
                    g.sync()?;
                    times[idx].push(start.elapsed().as_nanos() / reps as u128);
                }
            }
            eprintln!(
                "window {candidate:?} {r} {n} ns {:?}",
                times.map(|mut v| {
                    v.sort();
                    v[3]
                })
            );
        }
    }
    Ok(())
}
