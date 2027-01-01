use super::*;
mod coverage;
#[test]
fn launch_abi_rejects_mismatches() {
    let spec = kernel_spec(c"rotate").unwrap();
    assert_eq!(spec.signature, b"puuuu");
    assert!(spec.prepare(32, &mut [Argument::U32(0); 5]).is_err());
    assert!(spec.prepare(32, &mut []).is_err());
    assert!(kernel_spec(c"unknown_kernel").is_err());
    assert!(
        spec.prepare(
            1025,
            &mut [
                Argument::Buffer(0),
                Argument::U32(0),
                Argument::U32(0),
                Argument::U32(0),
                Argument::U32(0)
            ]
        )
        .is_err()
    );
    assert_eq!(kernel_spec(c"vision_linear").unwrap().unit, Unit::Vision);
    assert_eq!(kernel_spec(c"mmq_q8").unwrap().unit, Unit::Mmq);
    for (name, abi) in [
        (c"dense_norm_pack", "ppppuuuuuu"),
        (c"norm_rows", "ppppuuuuuup"),
        (c"norm_fp32_fixed", "pppuuu"),
        (c"pack_rows", "ppuuupuu"),
        (c"pack_glu", "pppuuuuuu"),
        (c"mmvq_iq3xxs", "pppuuqu"),
        (c"mmvq_iq2s", "pppuuqu"),
    ] {
        let s = kernel_spec(name).unwrap();
        assert_eq!(s.signature, abi.as_bytes());
        assert_eq!(s.unit, Unit::Core);
    }
    let s = kernel_spec(c"mmq_dense_iq2s_128").unwrap();
    assert_eq!(s.unit, Unit::Mmq);
    assert_eq!(s.lds, 61952);
    assert_eq!(s.signature, b"pppuuuup");
    for (symbol, abi) in [(c"op_commit", "puu"), (c"op_attn_128", "ppppuuuuuuuu")] {
        let spec = kernel_spec(symbol).unwrap();
        assert_eq!(spec.unit, Unit::Dense);
        assert_eq!(spec.signature, abi.as_bytes());
    }
    // Loaded by the Qwen4 and dense workers alike.
    for (symbol, abi) in [
        (c"embed_rows", "ppupuuuuuuuuu"),
        (c"mmvq_nvfp4", "pppuuqu"),
        (c"prompt_iq1m", "pppuuuup"),
        (c"routed_gu_iq1s", "ppppppupppu"),
        (c"window_down_bf16", "ppp"),
    ] {
        let spec = kernel_spec(symbol).unwrap();
        assert_eq!(spec.unit, Unit::Quants);
        assert_eq!(spec.signature, abi.as_bytes());
    }
}

#[test]
fn launch_abi_keeps_exact_order_and_sizes() {
    let spec = kernel_spec(c"rotate").unwrap();
    let mut args = [
        Argument::Buffer(0x12345678),
        Argument::U32(1),
        Argument::U32(2),
        Argument::U32(3),
        Argument::U32(4),
    ];
    let pointers = spec.prepare(32, &mut args).unwrap();
    for (arg, ptr) in args.iter_mut().zip(pointers) {
        let address = match arg {
            Argument::Buffer(v) | Argument::U64(v) => std::ptr::from_mut(v).cast(),
            Argument::U32(v) => std::ptr::from_mut(v).cast(),
        };
        assert_eq!(ptr, address);
    }
    args[2] = Argument::U64(2);
    assert!(spec.prepare(32, &mut args).is_err());
}

#[test]
fn static_kernel_indices_and_grid_bounds() {
    for (i, spec) in KERNELS.iter().enumerate() {
        assert_eq!(kernel_index(spec.name).unwrap(), i);
        assert!(spec.signature.len() <= 16 && spec.waves as usize * 32 <= spec.max);
    }
    for dims in [[0, 1], [1, 0], [1, 65536], [1 + u32::MAX as usize, 1]] {
        assert!(launch::grid_dimensions(dims).is_err());
    }
    assert_eq!(launch::grid_dimensions([7, 1]).unwrap(), [7, 1]);
}

#[test]
fn index_cache_checks_the_symbol_on_every_collision() {
    // A single slot forces all valid and invalid lookups to collide.
    let cache = SymbolIndex::<1>::default();
    for name in [c"rotate", c"vision_linear", c"mmq_q8", c"rotate"] {
        let expected = kernel_index(name).unwrap();
        assert_eq!(cache.resolve(name).unwrap(), expected);
        assert_eq!(cache.resolve(name).unwrap(), expected);
        assert!(cache.resolve(c"not_a_kernel").is_err());
    }
}

#[test]
#[ignore = "requires isolated gfx1201 driver"]
fn device_graph_replay_controls() -> Result<()> {
    use crate::hip::graph::Stream;
    let mut g = Gpu::open_dense()?;
    let output = g.alloc(64 * 4)?;
    let control = g.alloc(6 * 4)?;
    let stream = Stream::new()?;
    // Use an existing indexed kernel, so capture must preserve module launches
    // and reload three independent (destination, value) pairs on every replay.
    let dispatch = || {
        g.grid_on(
            stream.handle(),
            c"op_penalty",
            "probe",
            [1, 1],
            256,
            &mut [
                output.into(),
                control.into(),
                3u32.into(),
                1f32.to_bits().into(),
                0u32.into(),
            ],
        )
    };
    output.clear()?;
    control.upload(&[0u32, 1, 1, 1, 2, 1])?;
    dispatch()?;
    stream.drain()?;
    // SAFETY: g owns the module and allocations until after stream teardown.
    let aborted = unsafe {
        stream.capture(|| {
            dispatch()?;
            anyhow::bail!("injected interruption")
        })
    };
    assert_eq!(aborted.err().unwrap().to_string(), "injected interruption");
    let mut reference = [0f32; 64];
    output.clear()?;
    g.sync()?;
    for cycle in 0..32u32 {
        let graph = unsafe { stream.capture(dispatch) }?;
        for step in 0..4 {
            let mut params = [0u32; 6];
            for (j, pair) in params.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let index = (cycle + step + 16 * j as u32) % 64;
                let value = cycle + step + 1;
                pair.copy_from_slice(&[index, value]);
                reference[index as usize] -= value as f32;
            }
            control.upload(&params)?;
            graph.launch()?;
            stream.drain()?;
            let mut actual = [0f32; 64];
            output.read(&mut actual)?;
            assert_eq!(actual, reference);
        }
    }
    // Qualify replay cost for repeated tiny launches separately from inference.
    for width in [1, 40, 1400] {
        let batch = || {
            for _ in 0..width {
                dispatch()?;
            }
            Ok(())
        };
        let graph = unsafe { stream.capture(batch) }?;
        let mut times = [vec![], vec![]];
        for i in 0..12 {
            for side in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                if side == 0 {
                    batch()?;
                } else {
                    graph.launch()?;
                }
                stream.drain()?;
                if i >= 3 {
                    times[side].push(start.elapsed().as_nanos());
                }
            }
        }
        for v in &mut times {
            v.sort_unstable();
        }
        eprintln!(
            "graph probe width={width} direct_ns={} replay_ns={}",
            times[0][4], times[1][4]
        );
    }
    Ok(())
}
