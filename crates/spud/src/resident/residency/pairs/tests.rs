use super::*;

#[test]
fn loans_fail_closed_for_bad_geometry() {
    let mut pool = Pool::from_spans(&[
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(4096, 4096) },
    ]);
    for (n, sizes, ways) in [
        (4, [64, 8], 3),
        (8, [0, 16], 2),
        (8, [16, 32], 65),
        (8, [16, 32], 0),
        (65536, [16, 32], 4),
        (6000, [16, 32], 4),
    ] {
        assert!(PairLoan::reserve(&mut pool, n, sizes, ways).is_none());
    }
    let mut loan = PairLoan::reserve(&mut pool, 8, [16, 32], 1).unwrap();
    assert!(!loan.lend((
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(32, 16) },
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(64, 32) }
    )));
    assert!(loan.lend((
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(32, 16) },
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(48, 32) }
    )));
    assert!(!loan.lend((
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(80, 16) },
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(96, 32) }
    )));
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_pair_cache_eviction_probe_and_redzones() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let sizes = [16400, 4816];
    let stride = sizes.iter().sum::<usize>();
    let n = 12;
    let mut pool = Pool::from_spans(&[g.alloc(2048)?]);
    let mut loan = PairLoan::reserve(&mut pool, n, sizes, 3).unwrap();
    let mut targets = Vec::new();
    for _ in 0..3 {
        let dst = g.alloc(stride + 32)?;
        dst.upload(&vec![0x5au8; stride + 32])?;
        ensure!(loan.lend((dst.part(16, sizes[0]), dst.part(16 + sizes[0], sizes[1]))));
        targets.push(dst);
    }
    let bytes: Vec<u8> = (0..n * stride).map(|i| (i * 17 + i / 29) as u8).collect();
    let mut src = [Vec::new(), Vec::new()];
    for row in bytes.chunks_exact(stride) {
        for (i, x) in [&row[..sizes[0]], &row[sizes[0]..]].iter().enumerate() {
            let s = g.alloc(x.len())?;
            s.upload(x)?;
            src[i].push(u64::from(s));
        }
    }
    let pointers = [g.alloc(n * 8)?, g.alloc(n * 8)?];
    for (p, data) in pointers.iter().zip(&src) {
        p.upload(data)?;
    }
    let record = g.alloc(128 * 4)?;
    let scratch = g.alloc(16 * JOB)?;
    loan.reset(|id| id == 0)?;
    for (verify, ids, hits, fills) in [
        (false, vec![0u32, 1, 2, 3], 0, 3),
        (true, vec![1, 4, 2, 2, 3], 4, 0),
        (false, vec![1, 4, 2, 5], 2, 1),
        (false, vec![1, 4, 2, 3], 3, 0),
        (false, vec![6, 7, 8], 0, 3),
        (true, vec![1, 2, 3, 4, 6, 8], 2, 0),
        (false, vec![u32::MAX, 9, 9], 0, 1),
    ] {
        record.upload(&ids)?;
        loan.route(&g, pointers, record.floats(0, ids.len()), scratch, verify)?;
        let mut out = vec![0u32; ids.len()];
        record.read(&mut out)?;
        assert_eq!(out.iter().filter(|&&v| v >> 16 == 1).count(), hits);
        assert_eq!(out.iter().filter(|&&v| v >> 16 == 2).count(), fills);
        let mut live = [vec![0u64; n], vec![0u64; n]];
        for (p, data) in pointers.iter().zip(&mut live) {
            p.read(data)?;
        }
        for i in 0..n {
            if live[0][i] == src[0][i] {
                assert_eq!(live[1][i], src[1][i]);
                continue;
            }
            assert_ne!(i, 0);
            let way = loan.bases.iter().position(|&x| x == live[0][i]).unwrap();
            assert_eq!(live[1][i], live[0][i] + sizes[0] as u64);
            let mut copy = vec![0u8; stride + 32];
            targets[way].read(&mut copy)?;
            ensure!(copy[..16] == [0x5a; 16] && copy[stride + 16..] == [0x5a; 16]);
            ensure!(copy[16..16 + stride] == bytes[i * stride..(i + 1) * stride]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_pair_cache_two_banks() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let sizes = [96, 176];
    let stride = sizes[0] + sizes[1];
    const N: usize = 97;
    let source = g.alloc(N * stride)?;
    let bytes: Vec<_> = (0..N * stride)
        .map(|i| (i * 29 + i / stride) as u8)
        .collect();
    source.upload(&bytes)?;
    let pointers = [g.alloc(N * 8)?, g.alloc(N * 8)?];
    let record = g.alloc(N * 4)?;
    let scratch = g.alloc(16 * JOB)?;
    let src: Vec<_> = (0..N)
        .map(|i| u64::from(source.part(i * stride, stride)))
        .collect();
    let base = g.alloc(64 * (stride + 32))?;
    let state = g.alloc(4096)?;
    for capacity in [32, 33, 52, 63, 64] {
        let mut pool = Pool::from_spans(&[state]);
        let mut loan = PairLoan::reserve(&mut pool, N, sizes, 64).unwrap();
        base.upload(&vec![0x5au8; base.size()])?;
        for way in 0..capacity {
            let at = way * (stride + 32) + 16;
            ensure!(loan.lend((base.part(at, sizes[0]), base.part(at + sizes[0], sizes[1]))));
        }
        pointers[0].upload(&src)?;
        pointers[1].upload(&src.iter().map(|x| x + sizes[0] as u64).collect::<Vec<_>>())?;
        loan.reset(|id| id == 0)?;
        let mut keys = vec![None; capacity];
        let mut last = vec![0; capacity];
        for step in 1..=57usize {
            let verify = step % 5 == 0;
            let ids: Vec<_> = (0..if verify { N } else { 16 })
                .map(|i| ((i * 13 + step * 17) % N) as u32)
                .collect();
            record.upload(&ids)?;
            loan.route(&g, pointers, record.floats(0, ids.len()), scratch, verify)?;
            let mut out = vec![0u32; ids.len()];
            record.read(&mut out)?;
            let before = keys.clone();
            for (&id, &value) in ids.iter().zip(&out) {
                let expected = if id == 0 {
                    0
                } else if let Some(way) = before.iter().position(|x| *x == Some(id)) {
                    if !verify {
                        last[way] = step;
                    }
                    1
                } else if verify {
                    0
                } else {
                    let way = (0..capacity)
                        .filter(|&i| keys[i].is_none_or(|x| !ids.contains(&x)))
                        .min_by_key(|&i| (last[i], i))
                        .unwrap();
                    keys[way] = Some(id);
                    last[way] = step;
                    2
                };
                ensure!(
                    value == id | (expected << 16),
                    "unexpected tag {capacity}/{step}/{id}"
                );
            }
            let mut current = vec![0u64; N];
            let mut copy = vec![0u8; base.size()];
            base.read(&mut copy)?;
            for (k, p) in pointers.iter().enumerate() {
                p.read(&mut current)?;
                for i in 0..N {
                    let owner = keys.iter().position(|&x| x == Some(i as u32));
                    let addr = owner.map_or(src[i], |j| loan.bases[j]);
                    ensure!(current[i] == addr + if k == 0 { 0 } else { sizes[0] as u64 });
                }
            }
            for (i, row) in copy.chunks_exact(stride + 32).enumerate() {
                ensure!(row[..16] == [0x5a; 16] && row[16 + stride..] == [0x5a; 16]);
                if let Some(Some(id)) = keys.get(i) {
                    let start = *id as usize * stride;
                    ensure!(row[16..16 + stride] == bytes[start..start + stride]);
                } else {
                    ensure!(row.iter().all(|&x| x == 0x5a));
                }
            }
        }
    }
    Ok(())
}
