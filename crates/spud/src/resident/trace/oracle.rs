//! Compare GPU index scores and layer traces against the scalar reference.
use super::*;

// Re-score the actual llama.cpp queries and pooled keys on the GPU. This
// removes accumulated activation drift from the comparison of selected IDs.
#[test]
#[ignore = "requires SPUD_TRACE_DIR/index.bin and native gfx1201"]
fn s2_index() -> Result<()> {
    let base = PathBuf::from(env::var_os("SPUD_TRACE_DIR").context("set SPUD_TRACE_DIR")?);
    let mut file = BufReader::new(File::open(base.join("index.bin"))?);
    let mut gpu = Gpu::open()?;
    let k = gpu.alloc(572 * 128 * 4)?;
    let q = gpu.alloc(512 * 4)?;
    let scores = gpu.alloc(572 * 4)?;
    let positions = gpu.alloc(2052 * 4)?;
    gpu.quant = Some(gpu.alloc(4096)?);
    let mut peak = 0f64;
    for tokens in [2051usize, 2052, 2055, 2287, 2288, 2289] {
        let count = tokens / 4;
        for layer in (3..40).step_by(4) {
            let mut query = [0u8; 512 * 4];
            let mut keys = vec![0u8; 128 * count * 4];
            let mut expected = vec![0u8; count * 4];
            let mut keep = vec![0u8; (2048 + tokens % 4) * 4];
            file.read_exact(&mut query)?;
            file.read_exact(&mut keys)?;
            file.read_exact(&mut expected)?;
            file.read_exact(&mut keep)?;
            q.upload(&query)?;
            k.upload(&keys)?;
            launch!(
                gpu,
                c"index_scores",
                count.div_ceil(4),
                128,
                k,
                q,
                scores,
                count as u32
            );
            let mut got = vec![0f32; count];
            scores.read(&mut got)?;
            // Spud omits a uniform positive factor because only rank is used.
            let scaled: Vec<_> = got.iter().map(|x| x / 128f32.sqrt()).collect();
            let expected: Vec<_> = expected
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            let error = crate::relative(&expected, &scaled);
            ensure!(error <= 1e-5, "{tokens} layer {layer} score error {error}");
            peak = peak.max(error);
            let chosen = if count > 512 {
                // Also force the long decode selector on the smaller real
                // scores to check selection against both oracles.
                select_decode(&gpu, scores, positions, tokens)?;
                let mut ids = [0u32; 2052];
                positions.read(&mut ids)?;
                let reference = selected(&got, tokens);
                ensure!(ids[2051] == 0 && ids[..reference.len()] == reference);
                reference
            } else {
                (0..tokens as u32).collect()
            };
            ensure!(
                chosen.iter().copied().eq(keep
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)),
                "{tokens} layer {layer} selected positions"
            );
        }
    }
    ensure!(file.read(&mut [0])? == 0, "unexpected index records");
    eprintln!("60 index replays, max relative L2 {peak}");
    Ok(())
}

#[test]
#[ignore = "requires SPUD_TEST_MODEL, verified local pair and S2 recipe"]
fn s2_trace() -> Result<()> {
    let model = env::var("SPUD_TEST_MODEL")?;
    let base = PathBuf::from(env::var_os("SPUD_TRACE_DIR").context("set SPUD_TRACE_DIR")?);
    let mode = env::var("SPUD_TRACE_MODE")?;
    let case = env::var("SPUD_TRACE_CASE")?;
    ensure!(matches!(case.as_str(), "short" | "long" | "code"));
    ensure!(matches!(
        mode.as_str(),
        "scalar" | "scalar8" | "hip" | "hip8"
    ));
    let recipe = fs::read_to_string(base.join(format!("{case}.txt")))?;
    let mut input = Vec::new();
    for line in recipe.lines() {
        let (id, flag) = line.split_once(' ').context("invalid recipe")?;
        let id = id.parse::<u32>()?;
        ensure!(u64::from(id) < VOCAB && matches!(flag, "0" | "1"));
        input.push((id, flag == "1"));
    }
    ensure!((1..=4096).contains(&input.len()));
    let mut pack = Model::open(model.as_ref(), false)?;
    let mut trace = Trace {
        pos: 0,
        file: BufWriter::new(File::create(base.join(format!("{case}-{mode}.bin")))?),
    };
    if mode.starts_with("scalar") {
        ensure!(case == "short" && input.iter().all(|entry| entry.1));
        let mut state = if mode == "scalar8" {
            State::q8()
        } else {
            State::default()
        };
        for (p, (token, _)) in input.into_iter().enumerate() {
            trace.pos = p;
            let logits = state.observe(&mut pack, &mut Scalar, token, &mut trace)?;
            trace.values(40, "logits", &logits)?;
            trace.file.flush()?;
            eprintln!("{case}-{mode} position {p}");
        }
        return Ok(());
    }
    let mut limits = Fixture::try_parse_from([
        "fixture",
        "--model",
        &model,
        "--ctx",
        "16384",
        "--gpu-mib",
        "12288",
        "--cpu-activations",
        "fp32",
    ])?
    .limits;
    // The original HIP trace is the FP32 projection oracle.
    limits.kernels = plan::Kernels::default();
    let gpu = Gpu::open()?;
    let (placement, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &placement, limits.ctx as usize, threads)?;
    eprintln!(
        "{case}-{mode} GPU experts {}, threads {threads}",
        placement.gpu_experts
    );
    rt.cache.fp32 = mode == "hip";
    let mut cursor = Cursor::START;
    for (p, (id, take)) in input.into_iter().enumerate() {
        if p % 128 == 0 || (take && case != "code") {
            run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
            eprintln!("{case}-{mode} position {p}");
        }
        trace.pos = p;
        if case == "code" {
            ensure!(take);
            let logits = rt.step(&pack, &mut cursor, id, true, None)?;
            trace.values(40, "logits", &logits)?;
            continue;
        }
        rt.cache.selection = take.then(Default::default);
        rt.cache.details = (take && case == "short" && mode == "hip8").then(Default::default);
        let mut capture = |i, span: Span| {
            let mut values = [0.; 8192];
            span.read(&mut values)?;
            trace.values(i, "l_last", &values)
        };
        let logits = rt.step(
            &pack,
            &mut cursor,
            id,
            take,
            if take { Some(&mut capture) } else { None },
        )?;
        if let Some(details) = rt.cache.details.take() {
            details.into_inner().write(&mut trace)?;
        }
        if let Some(selection) = rt.cache.selection.take() {
            let selection = selection.into_inner();
            ensure!(selection.len() == 10);
            for (i, ids) in selection.iter().enumerate() {
                trace.indices(4 * i + 3, "selected", ids)?;
            }
            trace.values(40, "logits", &logits)?;
            trace.file.flush()?;
        }
    }
    trace.file.flush()?;
    run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
    Ok(())
}
