//! Standalone RDNA4 replay. Use the normal pack reader, gather, four DMA
//! slots, MMQ/MMVQ and inverse scatter. Only the top-eight order is captured.
//! Inputs and mixing coefficients are deterministic, not model activations.
use super::*;
use crate::resident::operators::mix::{Mix, Order, Sink};
use crate::resident::{
    moe::group_routes,
    profile::{Profile, RouteTrace},
    stream::Stream,
};
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    time::Instant,
};

const WIDE: [ExpertKernels; 4] = [
    REFERENCE,
    ExpertKernels {
        width: 32,
        gate: (IQ4_XS, c"mmvq_iq4", c"mmq_iq4_32"),
        up: (IQ4_XS, c"mmvq_iq4", c"mmq_iq4_32"),
        down: (Q4_K, c"mmvq_q4", c"mmq_q4_32"),
        fused: false,
    },
    WIDE_64,
    ExpertKernels {
        gate: (IQ4_XS, c"mmvq_iq4", c"mmq_iq4_glu"),
        fused: true,
        ..REFERENCE
    },
];
const Q4: (Encoding, &CStr, &CStr) = (Q4_K, c"mmvq_q4", c"mmq_q4");
const Q5: (Encoding, &CStr, &CStr) = (Q5_K, c"mmvq_q5", c"mmq_q5_16");
const Q6: (Encoding, &CStr, &CStr) = (Q6_K, c"mmvq_q6", c"mmq_q6_16");

fn input(gpu: &mut Gpu, tokens: usize) -> Result<Span> {
    let x = gpu.alloc(tokens * 2048 * 4)?;
    x.upload(
        &(0..tokens * 2048)
            .map(|i| ((i * 53 + i / 2048 * 23) % 255) as f32 / 128. - 127. / 128.)
            .collect::<Vec<_>>(),
    )?;
    Ok(x)
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_expert_tile_boundaries() -> Result<()> {
    let mut g = Gpu::open()?;
    let runs = [1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257];
    let mut routes = vec![];
    for (id, n) in runs.into_iter().enumerate() {
        routes.extend((0..n).map(|token| token << 8 | id as u32));
    }
    let n = routes.len();
    let mut matrices = vec![];
    for (index, bytes) in [136, 136, 144].into_iter().enumerate() {
        let mut data = vec![0u8; runs.len() * 4096 * bytes];
        for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 43 + i / 4096 + j * 37 + index * 71) as u8;
            }
            b[1] = 0x0c;
            if index == 2 {
                b[3] = 0x10;
            }
        }
        let w = g.alloc(data.len())?;
        w.upload(&data)?;
        matrices.push(w);
    }
    let x = input(&mut g, 257)?;
    g.quant = Some(g.alloc((n + 64) * 64 * 36)?);
    let work = g.alloc(n * 1028 * 4)?;
    let out = g.alloc((n * 2048 + 1) * 4)?;
    let mut expected = vec![];
    let mut activated = vec![];
    for trial in WIDE {
        g.policy.trial = trial;
        let mut y = vec![f32::NAN; n * 2048 + 1];
        out.upload(&y)?;
        work.clear()?;
        experts(
            &g,
            [matrices[0], matrices[1], matrices[2]],
            x,
            work,
            out,
            Routes::Prompt(&routes),
        )?;
        out.read(&mut y)?;
        assert!(y.pop().unwrap().is_nan());
        assert!(y.iter().all(|v| v.is_finite()));
        // pack_swiglu writes only the quantized down input. Reconstruct its
        // FP32 activation from the untouched gate and up rows for comparison
        // with the fused GLU epilogue, which already writes activated rows.
        let gate_rows = work.floats(0, n * 512);
        if !trial.fused {
            let up = work.floats(n * 512, n * 512);
            g.launch(c"swiglu", n * 2, 256, &mut [gate_rows.into(), up.into()])?;
        }
        let mut gate = vec![0f32; n * 512];
        gate_rows.read(&mut gate)?;
        if expected.is_empty() {
            expected = y;
            activated = gate;
            continue;
        }
        // The upstream GLU changes FP32 operation order. Check the actual
        // epilogue before DS4 requantization can magnify a one-ulp change.
        for (row, (a, b)) in activated
            .as_chunks::<512>()
            .0
            .iter()
            .zip(gate.as_chunks::<512>().0.iter())
            .enumerate()
        {
            let error = crate::relative(a, b);
            assert!(
                error < 1e-5,
                "{:?} pair {row}, L2 {error}, expected {:?}, got {:?}",
                trial.gate.2,
                &a[..18],
                &b[..18]
            );
        }
        if !trial.fused {
            assert!(
                y.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    Ok(())
}

fn tensors(pack: &Model, layer: usize) -> [&Tensor; 3] {
    ["gate", "up", "down"].map(|projection| {
        let name = format!("blk.{layer}.ffn_{projection}_exps.weight");
        pack.inventory
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
    })
}

// Compare the two ways of constructing the exact same D4 input to MMQ.
// Keep route uploads and validation outside the timer. Reuse one output
// slab across the resident group and each consecutive eight-expert slot.
fn measure_packing(g: &mut Gpu, x: Span, routes: &[u32], split: usize) -> Result<()> {
    let tokens = x.size() / (2048 * 4);
    let table = g.alloc(size_of_val(routes))?;
    table.upload(routes)?;
    let dst = g.quant.unwrap();
    let src = g.alloc((tokens + 64) * 16 * 144)?;
    let mut groups = vec![];
    if split > 0 {
        groups.push((table, split));
    }
    let mut runs = routes[split..].chunk_by(|a, b| a & 255 == b & 255);
    let mut offset = split;
    while offset < routes.len() {
        let n = runs.by_ref().take(8).map(<[u32]>::len).sum();
        groups.push((table.floats(offset, n), n));
        offset += n;
    }
    let prepare = |g: &mut Gpu| -> Result<()> {
        g.quant = Some(src);
        let result = pack(g, x, 2048, 2048, tokens, 1, None);
        g.quant = Some(dst);
        result.map(|_| ())
    };
    let gather = |g: &Gpu, ids: Span, n: usize| {
        g.grid(
            c"gather_d4",
            "gather_d4",
            [(9 * n).div_ceil(128), 16],
            128,
            &mut [
                src.into(),
                dst.into(),
                ids.into(),
                u32::try_from(tokens)?.into(),
                u32::try_from(n)?.into(),
            ],
        )
    };
    prepare(g)?;
    for &(ids, n) in &groups {
        let mut expected = vec![0u8; (n + 64) * 16 * 144];
        let mut actual = expected.clone();
        let active = dst.part(0, expected.len());
        active.clear()?;
        pack(g, x, 2048, 2048, n, 1, Some(ids))?;
        active.read(&mut expected)?;
        active.clear()?;
        gather(g, ids, n)?;
        active.read(&mut actual)?;
        ensure!(
            actual == expected,
            "indexed D4 gather changed packed inputs"
        );
    }
    let mut samples = vec![];
    for round in 0..6 {
        let mut times = [0; 2];
        for indexed in [round % 2 == 1, round % 2 == 0] {
            let start = Instant::now();
            if indexed {
                prepare(g)?;
            }
            for &(ids, n) in &groups {
                if indexed {
                    gather(g, ids, n)?;
                } else {
                    pack(g, x, 2048, 2048, n, 1, Some(ids))?;
                }
            }
            g.sync()?;
            times[indexed as usize] = start.elapsed().as_micros();
        }
        if round > 0 {
            samples.push(times);
        }
    }
    eprintln!("D4 per-pair/indexed us={samples:?}");
    Ok(())
}

// A single layer suffices for the isolated sweep. No decoder loading,
// inference or CPU fallback is included in these kernel timings.
fn replay(pack: &Model, layer: usize, trace: &RouteTrace, trials: &[ExpertKernels]) -> Result<()> {
    let mut g = Gpu::open()?;
    let mut host = vec![];
    let mut device = vec![];
    let mut file = spud_reference::WeightSource::reader(pack)?;
    let [gate, up, down] = tensors(pack, layer);
    for trial in trials {
        ensure!(
            [gate.encoding, up.encoding, down.encoding] == [trial.gate.0, trial.up.0, trial.down.0]
        );
    }
    for t in [gate, up, down] {
        let size = t.stored_bytes as usize;
        ensure!(size == 256 * expert_bytes(t.encoding));
        let mut data = vec![0u8; size];
        file.seek(SeekFrom::Start(t.offset))?;
        file.read_exact(&mut data)?;
        let w = g.alloc(size)?;
        w.upload(&data)?;
        device.push(w);
        host.push(cpu::Matrix {
            overflow: None,
            first: 0,
            encoding: t.encoding,
            data: data.into(),
        });
    }
    let weights = [device[0], device[1], device[2]];
    let triple = g.bytes / 256;
    let n = trace.ids.len() / 8;
    ensure!(trace.ids.len() == 8 * n && (128..=4096).contains(&n) && trace.resident <= 256);
    ensure!(
        pack.spec.compact_experts()
            && trace
                .ids
                .iter()
                .all(|&id| usize::from(id) < pack.spec.num_experts()),
        "trace outside expert range"
    );
    let mut scores = vec![-100f32; n * 256];
    for (ids, row) in trace
        .ids
        .as_chunks::<8>()
        .0
        .iter()
        .zip(scores.as_chunks_mut::<256>().0.iter_mut())
    {
        for (rank, &id) in ids.iter().enumerate() {
            ensure!(row[id as usize] == -100., "duplicate expert");
            row[id as usize] = -(rank as f32) * 0.25;
        }
    }
    let mut routes = vec![];
    let mut mix = vec![0f32; 16 * n];
    let split = group_routes(&scores, trace.resident, &mut routes, &mut mix, None, None)?;
    let x = input(&mut g, n)?;
    let work = g.alloc(n * 8 * 1028 * 4)?;
    let out = g.alloc(n * 8 * 2048 * 4)?;
    let coefficients = g.alloc(n * 16 * 4)?;
    let gate = g.alloc(n * 4)?;
    gate.clear()?;
    let y = g.alloc(n * 2048 * 4)?;
    g.quant = Some(g.alloc((n * 8 + 64) * 64 * 36)?);
    let ring = crate::plan::stage_bytes(n, triple, g.policy.stage_triples);
    let mut stream = Stream::new(g.alloc(ring)?)?;
    eprintln!(
        "layer={layer} trace={}:{} pairs={}/{} triple={triple} ring={ring} scratch={}",
        trace.position,
        trace.layer,
        split,
        routes.len(),
        g.bytes - triple * 256
    );
    let submit = |g: &Gpu, stream: &mut Stream, staged: bool| -> Result<()> {
        let boundary = if staged { split } else { routes.len() };
        coefficients.upload(&mix)?;
        experts(
            g,
            weights,
            x,
            work,
            out,
            Routes::Prompt(&routes[..boundary]),
        )?;
        if staged {
            stream.run(
                g,
                [&host[0], &host[1], &host[2]],
                &routes[split..],
                (
                    x,
                    None,
                    work,
                    out.floats(split * 2048, (routes.len() - split) * 2048),
                ),
                None,
                None,
            )?;
        }
        // Zero the shared term. Only the original ordered scatter is timed.
        Mix {
            rows: out,
            far: None,
            order: Order::Placed,
            weights: (coefficients, 16),
            shared: Some((x, 2048, gate)),
            n: 2048,
            top: 8,
        }
        .run(g, n, Sink::Rows(y))
    };
    let mut reference = vec![0f32; n * 2048];
    let mut actual = reference.clone();
    for (i, &trial) in trials.iter().enumerate() {
        g.policy.trial = trial;
        out.clear()?;
        y.clear()?;
        submit(&g, &mut stream, false)?;
        y.read(&mut actual)?;
        assert!(actual.iter().all(|x| x.is_finite()) && actual.iter().any(|&x| x != 0.));
        if i == 0 {
            reference.copy_from_slice(&actual);
        } else if trial.fused {
            eprintln!(
                "fused relative L2 after DS4 and mix = {}",
                crate::relative(&reference, &actual)
            );
        } else {
            assert!(
                actual
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let mut staged = vec![0f32; n * 2048];
        out.clear()?;
        y.clear()?;
        submit(&g, &mut stream, true)?;
        y.read(&mut staged)?;
        assert!(
            staged
                .iter()
                .zip(&actual)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    // Run split diagnostics separately from complete group timings.
    let mut profile = Profile::new(false, None);
    profile.sync_groups = true;
    profile.begin(false, n);
    g.diagnostics.profile = Some(profile.into());
    g.policy.trial = trials[0];
    for _ in 0..5 {
        submit(&g, &mut stream, false)?;
    }
    g.sync()?;
    eprintln!(
        "components {}",
        serde_json::to_string(&g.diagnostics.profile.take())?
    );
    let mut samples = vec![vec![]; trials.len()];
    for round in 0..6 {
        for index in 0..trials.len() {
            let i = (round + index) % trials.len();
            g.policy.trial = trials[i];
            let mut times = [0; 2];
            let before = stream.bytes;
            for staged in [round % 2 == 1, round % 2 == 0] {
                let start = Instant::now();
                submit(&g, &mut stream, staged)?;
                g.sync()?;
                times[staged as usize] = start.elapsed().as_micros();
            }
            if round != 0 {
                samples[i].push(times);
            } else if i == 0 {
                eprintln!("upload={}", stream.bytes - before);
            }
        }
    }
    for (trial, times) in trials.iter().zip(samples) {
        eprintln!(
            "{:?}/{:?} resident/mixed us={times:?}",
            trial.gate.2, trial.down.2
        );
    }
    g.policy.trial = trials[0];
    let mut times = vec![];
    for round in 0..6 {
        let start = Instant::now();
        for (token, ids) in trace.ids.as_chunks::<8>().0.iter().take(128).enumerate() {
            let ids = std::array::from_fn::<_, 8, _>(|i| u32::from(ids[i]));
            experts(
                &g,
                weights,
                x.floats(token * 2048, 2048),
                work,
                out,
                Routes::Decode(&ids),
            )?;
        }
        g.sync()?;
        if round > 0 {
            times.push(start.elapsed().as_secs_f64() * 1e6 / 128.);
        }
    }
    eprintln!("eight MMVQ pairs us={times:?}");
    if trials[0].gate.0 == IQ4_XS {
        measure_packing(&mut g, x, &routes, split)?;
    }
    Ok(())
}

fn sharing(gate: Part, down: Part) -> ExpertKernels {
    ExpertKernels {
        gate,
        up: gate,
        down,
        ..REFERENCE
    }
}

#[test]
fn trials_name_one_encoding_for_gate_and_up() {
    for (gate, down) in [(Q4, Q5), (Q4, Q6), (Q5, Q6)] {
        let trial = sharing(gate, down);
        assert!([trial.gate.0, trial.up.0, trial.down.0] == [gate.0, gate.0, down.0]);
    }
    for trial in &WIDE {
        assert!([trial.gate.0, trial.up.0, trial.down.0] == [IQ4_XS, IQ4_XS, Q4_K]);
    }
}

#[test]
#[ignore = "requires verified SPUD_TEST_MODEL and SPUD_ROUTE_TRACE"]
fn measure_expert_replay() -> Result<()> {
    let file = BufReader::new(File::open(env::var("SPUD_ROUTE_TRACE")?)?);
    let row = env::var("SPUD_TRACE_ROW")
        .unwrap_or_else(|_| "0".to_owned())
        .parse()?;
    let trace: RouteTrace =
        serde_json::from_str(&file.lines().nth(row).context("missing trace row")??)?;
    ensure!(trace.layer < 40);
    let pack = Model::open(Path::new(&env::var("SPUD_TEST_MODEL")?), false)?;
    replay(&pack, trace.layer, &trace, &WIDE)?;
    if let Some(path) = env::var_os("SPUD_SECONDARY_MODEL") {
        let secondary = Model::open(Path::new(&path), false)?;
        ensure!(
            pack.inventory.ple_sha256 == secondary.inventory.ple_sha256,
            "different PLE"
        );
        for (gate, down, count) in [(Q4, Q5, 16), (Q4, Q6, 8), (Q5, Q6, 16)] {
            let layers: Vec<_> = (0..40)
                .filter(|&layer| {
                    tensors(&secondary, layer).map(|t| t.encoding) == [gate.0, gate.0, down.0]
                })
                .collect();
            ensure!(layers.len() == count, "unexpected secondary layout");
            replay(&secondary, layers[0], &trace, &[sharing(gate, down)])?;
        }
    }
    Ok(())
}
