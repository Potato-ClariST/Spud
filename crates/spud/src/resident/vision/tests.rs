use super::*;

#[test]
fn previous_turn_moves_features_once_and_respects_budget() -> Result<()> {
    let frame = |id| Image {
        start: 1,
        w: 1,
        h: 1,
        digest: [id; 32],
        rgb: RgbImage::new(0, 0),
        second: None,
        embedding: vec![1.; 4],
        backend: Some(Device::Gpu),
    };
    let mut budget = Budget::new(64);
    budget.reuse(vec![frame(1), frame(2), frame(1)]);
    assert!(budget.take([1; 32]).is_some());
    assert!(budget.take([1; 32]).is_some());
    assert!(budget.take([1; 32]).is_none());
    budget.reserve(0, 1, crate::plan::VISION_HOST as usize - 8)?;
    assert!(budget.take([2; 32]).is_none());
    Ok(())
}

#[test]
fn qwen_prefix_requires_identity_position_and_backend() -> Result<()> {
    let prior = Image {
        start: 1,
        w: 1,
        h: 1,
        digest: Sha256::digest(b"source").into(),
        rgb: RgbImage::new(0, 0),
        second: None,
        embedding: vec![1.; 2048],
        backend: Some(Device::Gpu),
    };
    let mut budget = Budget::new(3);
    let mut ids = vec![];
    assert!(reuse_prefix(&prior, Device::Cpu, "source", &mut ids, &mut budget)?.is_none());
    assert!(reuse_prefix(&prior, Device::Auto, "changed", &mut ids, &mut budget)?.is_none());
    let hit = reuse_prefix(&prior, Device::Auto, "source", &mut ids, &mut budget)?.unwrap();
    assert!(hit.matches(&prior));
    assert!(reuse_prefix(&prior, Device::Gpu, "source", &mut ids, &mut budget)?.is_none());
    assert_eq!(ids, [248053, 248056, 248054]);
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn long_vision_attention_global() -> Result<()> {
    let mut gpu = Gpu::open()?;
    let n = 1032usize;
    let mut values = vec![0f32; n * 3 * D];
    // Query the last block. Include a large score at the opposite boundary.
    for j in 0..n {
        for h in 0..16 {
            let i = j * 3 * D + h * H;
            values[i] = 1.;
            values[i + D] = if j == 0 { 8. * (H as f32).sqrt() } else { 0. };
            values[i + 2 * D..i + 2 * D + H].fill(if j == 0 { 1. } else { 0. });
        }
    }
    let qkv = gpu.alloc(values.len() * 4)?;
    let out = gpu.alloc(n * D * 4)?;
    qkv.upload(&values)?;
    let first = 1024usize;
    gpu.launch(
        c"vision_attention_long",
        16 * (n - first),
        32,
        &mut [
            qkv.into(),
            out.into(),
            (n as u32).into(),
            (first as u32).into(),
        ],
    )?;
    let mut actual = vec![0f32; (n - first) * D];
    out.floats(first * D, actual.len()).read(&mut actual)?;
    let expected = 8f32.exp() / (8f32.exp() + (n - 1) as f32);
    assert!(actual.iter().all(|x| (x - expected).abs() < 0.0001));
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn muse_position_zero_padding() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let (w, h, d) = (64usize, 16usize, 1536usize);
    let pos = g.alloc(32 * 32 * d * 4)?;
    let x = g.alloc(w * h * d * 4)?;
    let table: Vec<f32> = (0..32 * 32 * d).map(|i| (1 + i / d) as f32).collect();
    pos.upload(&table)?;
    let mut out = vec![0f32; w * h * d];
    x.upload(&out)?;
    g.launch(
        c"aux_position",
        w * h * d / 256,
        256,
        &mut [x.into(), pos.into(), (w as u32).into(), (h as u32).into()],
    )?;
    x.read(&mut out)?;
    for y in 0..h {
        for col in 0..w {
            let b = (col as f32 + 0.5) * 0.5 - 0.5;
            let expected: f32 = (0..32)
                .map(|j| (1.0 - (b - j as f32).abs()).max(0.) * (1.5 + (32 * j + 2 * y) as f32))
                .sum();
            assert_eq!(out[(y * w + col) * d], expected);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_vision_positions() -> Result<()> {
    let mut g = Gpu::open()?;
    for start in [2, 10] {
        g.images.push(Image {
            start,
            w: 3,
            h: 2,
            digest: [0; 32],
            rgb: RgbImage::new(0, 0),
            second: None,
            embedding: vec![],
            backend: None,
        });
    }
    // The first grid begins at time 2, the second at 7. Each has six
    // physical rows but consumes three logical positions.
    let positions = [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 2, 4],
        [2, 3, 2],
        [2, 3, 3],
        [2, 3, 4],
        [5, 5, 5],
        [6, 6, 6],
        [7, 7, 7],
        [7, 7, 8],
        [7, 7, 9],
        [7, 8, 7],
        [7, 8, 8],
        [7, 8, 9],
        [10, 10, 10],
        [11, 11, 11],
    ];
    for (heads, step, first) in [(2, 1, 0), (4, 1, 5), (1, 4, 0)] {
        let rows = (positions.len() - first).div_ceil(step);
        let mut values = vec![0f32; rows * heads * 128];
        for row in values.as_chunks_mut::<128>().0 {
            row[..32].fill(1.);
        }
        let data = g.alloc(values.len() * 4)?;
        data.upload(&values)?;
        g.rotate(data, heads, rows, 128, first as u32)?;
        data.read(&mut values)?;
        for (r, row) in values.as_chunks::<128>().0.iter().enumerate() {
            for j in 0..32 {
                let p = positions[first + r / heads * step][j % 3] as f64;
                let (s, c) = (p * 1e7f64.powf(-(j as f64) / 32.)).sin_cos();
                assert!((row[j] - c as f32).abs() < 1e-6 && (row[j + 32] - s as f32).abs() < 1e-6);
            }
        }
    }
    Ok(())
}

// Sharing one angle per row must not change any rotated value.
#[test]
#[ignore = "requires native gfx1201"]
fn device_rotate_shared_angles() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut seed = 0x2545_f491_u32;
    for (heads, rows, stride, pos, step) in [
        (32, 67, 128, 7, 1),
        (8, 1, 128, 262143, 1),
        (8, 300, 256, 200_003, 1),
        (4, 33, 128, 261_000, 1),
        (1, 513, 128, 3, 4),
    ] {
        let values = (0..heads * rows * stride)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 - 8388608.) / 65536.
            })
            .collect::<Vec<f32>>();
        let (shared, each) = (g.alloc(values.len() * 4)?, g.alloc(values.len() * 4)?);
        shared.upload(&values)?;
        each.upload(&values)?;
        let (stride, pos, step) = (stride as u32, pos as u32, step as u32);
        grid!(
            g,
            c"rotate",
            rows,
            1,
            32,
            shared,
            stride,
            pos,
            step,
            heads as u32
        );
        grid!(g, c"rotate_each", heads, rows, 32, each, stride, pos, step);
        let (mut a, mut b) = (vec![0f32; values.len()], vec![0f32; values.len()]);
        shared.read(&mut a)?;
        each.read(&mut b)?;
        assert!(a != values);
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{heads} heads"
        );
    }
    Ok(())
}

#[test]
fn backend_policy() {
    assert_eq!(Device::Auto.select(10, 10).unwrap(), Device::Gpu);
    assert!(Device::Auto.select(10, 9).is_err());
    assert_eq!(Device::Cpu.select(10, 11).unwrap(), Device::Cpu);
    assert!(Device::Gpu.select(10, 9).is_err());
}

#[test]
fn extending_images_keeps_old_projection_and_drops_pixels() {
    let frame = |start, digest| Image {
        start,
        w: 1,
        h: 1,
        digest: [digest; 32],
        rgb: RgbImage::new(32, 32),
        second: None,
        embedding: vec![],
        backend: None,
    };
    let mut prior = vec![frame(4, 1)];
    prior[0].embedding = vec![1.; 2048];
    prior[0].backend = Some(Device::Gpu);
    prior[0].release_pixels();
    assert!(prior[0].rgb.as_raw().is_empty());
    assert!(merge_images(
        &mut prior,
        vec![frame(4, 1), frame(33, 2)],
        Some(11),
        Device::Auto
    ));
    assert_eq!(prior[0].embedding, vec![1.; 2048]);
    assert!(prior[1].embedding.is_empty());
    assert!(!merge_images(
        &mut prior,
        vec![frame(4, 2)],
        Some(11),
        Device::Gpu
    ));
    assert!(prior[0].embedding.is_empty());
}

#[test]
fn cached_backend_and_uncached_workspace() {
    let image = |w, backend| Image {
        start: 0,
        w,
        h: 1,
        digest: [0; 32],
        rgb: RgbImage::new(0, 0),
        backend,
        second: None,
        embedding: if backend.is_some() {
            vec![0.; 2048 * w]
        } else {
            vec![]
        },
    };
    let items = [image(128, Some(Device::Cpu)), image(8, None)];
    assert_eq!(uncached_rows(&items, Device::Cpu), 32);
    assert_eq!(uncached_rows(&items, Device::Auto), 512);
    assert_eq!(uncached_rows(&items, Device::Gpu), 512);
    assert!(!items[0].cached_for(Device::Gpu));
    let mut prior = vec![image(128, Some(Device::Cpu))];
    assert!(!merge_images(
        &mut prior,
        vec![image(128, None)],
        None,
        Device::Gpu
    ));
    assert!(prior[0].embedding.is_empty());
}

#[test]
fn bounds_and_grid() {
    assert_eq!(bounded_grid(1024, 1024, 64).unwrap(), (8, 8));
    assert!(bounded_grid(1024, 1024, 16385).is_err());
    assert!(bounded_grid(1024, 1024, 0).is_err());
    assert_eq!(grid_size(320, 128).unwrap(), (10, 4));
    assert_eq!(grid_size(1024, 1024).unwrap(), (32, 32));
    assert_eq!(grid_size(3840, 2160).unwrap(), (60, 34));
    assert_eq!(grid_size(2160, 3840).unwrap(), (34, 60));
    assert_eq!(bounded_grid(3840, 2160, NATIVE).unwrap(), (120, 68));
    assert_eq!(external::grid(3840, 2160, FULL_HD, true).unwrap(), (69, 39));
    assert_eq!(external::grid(3840, 2160, NATIVE, true).unwrap(), (85, 48));
    assert_eq!(
        external::grid(1920, 1080, FULL_HD, false).unwrap(),
        (55, 31)
    );
    assert_eq!(external::grid(2048, 2048, NATIVE, false).unwrap(), (55, 55));
    assert_eq!(bounded_grid(1024, 1024, 256).unwrap(), (16, 16));
    assert_eq!(grid_size(1, 1).unwrap(), (3, 3));
    assert!(grid_size(8192, 8192).is_err());
    assert!(grid_size(1, 100).is_err());
    for bad in [
        "https://example.com/",
        "data:image/png;base64,abc!",
        "data:image/jpeg;base64,YQ==",
    ] {
        assert!(append(&mut vec![], bad, &mut vec![]).is_err());
    }
}

#[test]
#[ignore = "requires a vision pack, PNG and llama.cpp mtmd FP32 reference"]
fn projector_reference() -> Result<()> {
    let pack = Model::open(
        std::path::Path::new(&std::env::var("SPUD_TEST_MODEL")?),
        false,
    )?;
    let png = std::fs::read(std::env::var("SPUD_TEST_IMAGE")?)?;
    let file = std::env::var("SPUD_TEST_EMBEDDINGS")?;
    let url = format!("data:image/png;base64,{}", STANDARD.encode(png));
    let (mut images, mut ids) = (vec![], vec![]);
    append(&mut images, &url, &mut ids)?;
    let image = &mut images[0];
    image.encode(
        &pack,
        || Ok(()),
        |name, x| {
            compare(name, x, &std::fs::read(format!("{file}.{name}"))?);
            Ok(())
        },
    )?;
    assert_eq!(ids.len(), image.embedding.len() / 2048 + 2);
    compare("projector", &image.embedding, &std::fs::read(file)?);
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and the independent projector fixture"]
fn hip_projector_reference() -> Result<()> {
    let pack = Model::open(
        std::path::Path::new(&std::env::var("SPUD_TEST_MODEL")?),
        false,
    )?;
    let file = std::env::var("SPUD_TEST_EMBEDDINGS")?;
    let (_, mut images) = prompt(
        &pack,
        std::path::Path::new(&std::env::var("SPUD_TEST_IMAGE")?),
        "Test",
        None,
    )?;
    let image = &mut images[0];
    let mut gpu = Gpu::open()?;
    let work = gpu.alloc(device::required(&pack, image.w * image.h * 4))?;
    let mut trace = |name: &str, x: &[f32]| {
        compare(name, x, &std::fs::read(format!("{file}.{name}"))?);
        Ok(())
    };
    device::encode(
        &gpu,
        work,
        &pack,
        &mut device::Uploads::new(&pack)?,
        image,
        || Ok(()),
        Some(&mut trace),
    )?;
    compare("HIP projector", &image.embedding, &std::fs::read(file)?);
    let hip = std::mem::take(&mut image.embedding);
    image.encode(&pack, || Ok(()), |_, _| Ok(()))?;
    let rel = crate::relative(&image.embedding, &hip);
    eprintln!("HIP vs CPU relative L2 {rel}");
    assert!(rel < 1e-3);
    Ok(())
}
fn compare(name: &str, output: &[f32], reference: &[u8]) {
    assert_eq!(reference.len(), output.len() * 4);
    let (mut dot, mut aa, mut bb, mut diff) = (0., 0., 0., 0.);
    for (&x, b) in output.iter().zip(reference.as_chunks::<4>().0) {
        let (x, y) = (x as f64, f32::from_le_bytes(*b) as f64);
        dot += x * y;
        aa += x * x;
        bb += y * y;
        diff += (x - y).powi(2);
    }
    let cosine = dot / (aa * bb).sqrt();
    let relative = (diff / bb).sqrt();
    eprintln!("{name} cosine {cosine:.6}, relative L2 {relative:.6}");
    assert!(cosine > 0.99 && relative < 0.15);
}

#[test]
fn many_images_share_a_budget_and_fail_before_mutating_the_prompt() -> Result<()> {
    let url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    let (mut images, mut ids) = (vec![], vec![]);
    let mut budget = Budget::new(65 * 11);
    for _ in 0..65 {
        append_bounded(&mut images, url, &mut ids, 256, &mut budget)?;
    }
    assert!(append_bounded(&mut images, url, &mut ids, 256, &mut budget).is_err());
    assert_eq!((images.len(), ids.len()), (65, 65 * 11));
    let mut budget = Budget::new(usize::MAX);
    budget.reserve(0, 1, crate::plan::VISION_HOST as usize)?;
    assert!(append_bounded(&mut images, url, &mut ids, 256, &mut budget).is_err());
    assert_eq!((images.len(), ids.len()), (65, 65 * 11));
    Ok(())
}
