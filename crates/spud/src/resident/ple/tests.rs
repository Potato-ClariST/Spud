use super::*;
use spud_format::graph::TABLE;
use spud_reference::Model;

#[test]
fn failed_port_cannot_spin_on_issued_credit() {
    #[link(name = "ple_test", kind = "static")]
    unsafe extern "C" {
        fn spud_pages_failed_port_test() -> u32;
    }
    assert_eq!(unsafe { spud_pages_failed_port_test() }, 0);
}
#[test]
fn disconnected_prefetch_fails_cleanup_without_a_reader() {
    for taken in [false, true] {
        let (tx, done) = mpsc::sync_channel(1);
        let rows = [[0; 16]];
        let cancel = Arc::new(AtomicBool::new(false));
        let mut pipeline = Pipeline {
            join_wait: Default::default(),
            idle: None,
            pending: Some(Pending {
                rows: rows.into(),
                cancel: cancel.clone(),
                done,
            }),
        };
        drop(tx);
        if taken {
            assert!(
                pipeline
                    .take(&rows)
                    .unwrap_err()
                    .is::<mpsc::RecvTimeoutError>()
            );
        } else {
            assert!(pipeline.drain().unwrap_err().is::<mpsc::RecvError>());
            assert!(cancel.load(Ordering::Relaxed));
        }
        assert_eq!(
            pipeline.drain().unwrap_err().to_string(),
            "PLE reader missing after prefetch"
        );
    }
}

#[test]
fn failed_spawn_reads_inline_in_order() -> Result<()> {
    let caller = std::thread::current().id();
    let jobs = (0..3).map(|i| move || Ok((i, std::thread::current().id() == caller)));
    let results = std::thread::scope(|scope| {
        let mut attempts = 0;
        run_lanes(jobs, |job| {
            attempts += 1;
            if attempts == 2 {
                return Err(std::io::Error::other("simulated spawn failure"));
            }
            std::thread::Builder::new().spawn_scoped(scope, job)
        })
    });
    assert_eq!(
        results.into_iter().collect::<Result<Vec<_>>>()?,
        [(0, false), (1, true), (2, false)]
    );
    Ok(())
}

#[test]
fn recent_cache_hit_is_not_evicted() {
    let mut tags = [u32::MAX; 8];
    for key in [0, 8] {
        install_tag(&mut tags, key);
    }
    assert!(touch(&mut tags, 0));
    install_tag(&mut tags, 16);
    assert!(lookup(&tags, 8).is_none());
    assert!(touch(&mut tags, 0));
    assert!(touch(&mut tags, 16));
    install_tag(&mut tags, 24);
    assert!(lookup(&tags, 0).is_none());
    assert!(lookup(&tags, 16).is_some());
    assert!(lookup(&tags, 24).is_some());
}
#[test]
fn two_way_conflicts_and_q8_oracle() -> Result<()> {
    let mut tags = vec![u32::MAX; 16];
    for key in [0, 16, 3, 19] {
        install_tag(&mut tags, key);
    }
    for key in [0, 16, 3, 19] {
        assert!(lookup(&tags, key).is_some());
    }
    for scale in [0u16, 1, 0x3800, 0xbc00, 0x8000, 0x7bff] {
        let mut src = [0u8; 34];
        src[..2].copy_from_slice(&scale.to_le_bytes());
        for (i, b) in src[2..].iter_mut().enumerate() {
            *b = (i * 13) as u8;
        }
        let mut oracle = [0.; 32];
        let mut actual = oracle;
        quant::block(Encoding::Q8_0, &src, &mut oracle)?;
        decode_block(Encoding::Q8_0, &src, &mut actual)?;
        assert_eq!(oracle.map(f32::to_bits), actual.map(f32::to_bits));
    }
    Ok(())
}

#[test]
fn prompt_lanes_share_the_queue_depth() {
    for depth in 1..=64 {
        let capacity = ACTIVE.min(depth as usize) * BATCH;
        for pages in 0..=capacity {
            let depths: Vec<_> = lane_depths(depth, pages, BATCH).collect();
            assert_eq!(depths.len(), pages.div_ceil(BATCH));
            assert!(depths.iter().all(|&d| d > 0));
            assert_eq!(
                depths.iter().sum::<u32>(),
                if pages == 0 { 0 } else { depth }
            );
        }
    }
}

#[test]
#[ignore = "requires Rust 70K token fixture and verified Q4_K_XL pack on NVMe"]
fn measure_ple_geometry() -> Result<()> {
    use crate::resident::{Cursor, addresses};
    let pack = Model::open(
        std::path::Path::new(&std::env::var("SPUD_TEST_MODEL")?),
        false,
    )?;
    let tokens: Vec<u32> = serde_json::from_slice(&std::fs::read(std::env::var("SPUD_PLE_IDS")?)?)?;
    ensure!(tokens.len() == 69999);
    let mut cursor = Cursor::START;
    let ple_hash = pack.ple_hash()?;
    let rows = tokens[..4096]
        .iter()
        .map(|&id| addresses(ple_hash, cursor.consume(id)))
        .collect::<Vec<_>>();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let mut oracle = None;
    let mut configs = [
        (8, 128),
        (12, 256),
        (16, 128),
        (8, 256),
        (12, 128),
        (16, 256),
    ];
    for pass in 0..3 {
        for (active, batch) in configs {
            let mut reader = Reader::open_config(&pack, active, batch)?;
            reader.expand(16 << 30);
            let mut p = Pipeline::new(reader);
            let start = Instant::now();
            p.prefetch(&pool, rows.clone());
            let values = p.take(&rows)?.unwrap();
            let elapsed = start.elapsed().as_secs_f64();
            assert_eq!(oracle.get_or_insert_with(|| values.clone()), &values);
            eprintln!(
                "GEOMETRY {pass} {active} {batch} {} {elapsed}",
                p.reader().reads
            );
        }
        configs.rotate_left(2);
    }
    Ok(())
}

#[test]
#[ignore = "requires SPUD_TEST_MODEL on a local Windows SSD"]
fn checked_ple_reads() -> Result<()> {
    let model = std::path::PathBuf::from(std::env::var_os("SPUD_TEST_MODEL").unwrap());
    let mut pack = Model::open(&model, false)?;
    let mut reader = Reader::open(&pack)?;
    let per = reader.per;
    let collision = (per * SLOTS) as u64;
    let mut rows = [0; 16];
    rows[1] = per as u64 - 1;
    rows[2] = per as u64;
    rows[3] = ROWS - 1;
    reader.begin(rows)?;
    assert_eq!(reader.reads, 3);
    reader.finish()?;
    reader.begin(rows)?;
    assert_eq!(reader.reads, 3);
    reader.finish()?;
    rows[4] = collision;
    for _ in 0..2 {
        reader.begin(rows)?;
        let got = reader.finish()?;
        for (y, row) in got.as_chunks::<128>().0.iter().zip(rows) {
            assert_eq!(y.as_slice(), pack.row(TABLE, row)?);
        }
    }
    assert!(reader.begin([ROWS; 16]).is_err());
    // One real read followed by a page past EOF. Windows may report
    // the failed operation on submission or completion. Both must
    // leave the events and backing pages safe to reuse after drain.
    let invalid = [0u32, u32::MAX];
    let submit = unsafe { spud_pages_begin(reader.handle, invalid.as_ptr(), 2, 1) };
    let completion = reader.drain();
    assert!(submit != 0 || completion.is_err());
    reader.begin([90; 16])?;
    assert_eq!(&reader.finish()?[..128], pack.row(TABLE, 90)?);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let mut pipeline = Pipeline::new(reader);
    let distinct = std::array::from_fn(|i| (i * per) as u64);
    for depth in [1, 3, 4, 8, 16] {
        let reader = pipeline.reader();
        reader.depth = depth;
        reader.cold();
        reader.begin(distinct)?;
        for (actual, row) in reader.finish()?.as_chunks::<128>().0.iter().zip(distinct) {
            assert_eq!(actual.as_slice(), pack.row(TABLE, row)?);
        }
    }
    // Bulk reads span three groups of lanes, revisit cached pages and
    // collide within a group. Every token must match the scalar rows.
    let reader = pipeline.reader();
    reader.cold();
    let total = 2 * ACTIVE * BATCH / 16 + 32;
    let mut bulk: Vec<Rows> = (0..total)
        .map(|t| std::array::from_fn(|j| ((t * 16 + j) * per) as u64))
        .collect();
    bulk.push(rows);
    bulk.extend_from_within(..4);
    // Retain the original 160-token within-cache control, independently
    // of the larger banks used for the eviction and cancellation checks.
    let mut small = bulk[..160].to_vec();
    small.push(rows);
    small.extend_from_within(..4);
    let before = reader.reads;
    let mut short = vec![0.; small.len() * 2048];
    reader.read_rows(&small, &mut short, || Ok(true))?;
    assert_eq!(reader.reads - before, 160 * 16 + 2);
    assert_eq!(&short[..4 * 2048], &short[161 * 2048..]);
    reader.cold();
    let before = reader.reads;
    let mut values = vec![0.; bulk.len() * 2048];
    reader.read_rows(&bulk, &mut values, || Ok(true))?;
    // Both banks together exceed the page cache. The first 64 pages
    // are evicted. The slot-zero collision is now in the first bank.
    assert!(reader.active * reader.batch * 2 >= reader.tags.len() + 64);
    assert_eq!(reader.reads - before, (total * 16 + 1 + 64) as u64);
    for (row, &id) in values
        .as_chunks::<128>()
        .0
        .iter()
        .zip(bulk.iter().flatten())
    {
        assert_eq!(row.as_slice(), pack.row(TABLE, id)?);
    }
    reader.cold();
    let mut partial = vec![-1.; bulk.len() * 2048];
    let mut groups = 0;
    reader.read_rows(&bulk, &mut partial, || {
        groups += 1;
        Ok(groups == 1)
    })?;
    let first = 2 * ACTIVE * BATCH / 16;
    assert_eq!(partial[..first * 2048], values[..first * 2048]);
    assert!(partial[first * 2048..].iter().all(|&v| v == -1.));
    for depth in [1, 3, 7, 9, 16] {
        let reader = pipeline.reader();
        reader.depth = depth;
        reader.cold();
        partial.fill(-1.);
        reader.read_rows(&bulk, &mut partial, || Ok(true))?;
        assert_eq!(partial, values);
        reader.cold();
        reader.jobs = Some(Vec::new());
        let start = reader.reads;
        let joined = pipeline.join_wait;
        pipeline.prefetch(&pool, bulk.clone());
        let result = pipeline.take(&bulk)?.unwrap();
        assert_eq!(result, values);
        let addr = result.as_ptr();
        pipeline.recycle(result);
        assert_eq!(pipeline.reader().staging.as_ptr(), addr);
        let wait = pipeline.join_wait - joined;
        let reader = pipeline.reader();
        let jobs = reader.jobs.take().unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].tokens, bulk.len());
        assert_eq!(jobs[0].pages, reader.reads - start);
        assert!(jobs[0].work_s >= jobs[0].lanes_s);
        assert_eq!(jobs[0].join_s, wait.as_secs_f64());
        if depth > 1 {
            assert_eq!(reader.workers.as_ref().unwrap().0, depth);
        }
    }
    // A row cache hit can outlive a page collision. Resolve all hits
    // before replacing rows, even when two rows have the same slot.
    let reader = pipeline.reader();
    reader.expand(160 << 20);
    assert!(!reader.row_tags.is_empty() && reader.row_tags.len().is_multiple_of(2));
    reader.depth = 64;
    reader.cold();
    reader.read_rows(&bulk, &mut partial, || Ok(true))?;
    assert_eq!(partial, values);
    let mut clash = [0u64; 16];
    clash[1] = reader.row_tags.len() as u64;
    for _ in 0..2 {
        reader.begin(clash)?;
        let actual = reader.finish()?;
        for (row, id) in actual.as_chunks::<128>().0.iter().zip(clash) {
            assert_eq!(row.as_slice(), pack.row(TABLE, id)?);
        }
    }
    let batch = vec![rows; 128];
    // Hold the reader until a poll cancels this matching tile. The
    // partially filled output must never reach the next request.
    let (tx, done) = mpsc::sync_channel(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let reader = pipeline.idle.take().unwrap();
    pipeline.pending = Some(Pending {
        rows: batch.clone().into(),
        cancel: cancel.clone(),
        done,
    });
    let held = std::thread::spawn(move || {
        let deadline = Instant::now() + std::time::Duration::from_secs(3);
        while !cancel.load(Ordering::Relaxed) && Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        tx.send((reader, Ok(Vec::new()))).unwrap();
        cancel.load(Ordering::Relaxed)
    });
    let error = pipeline
        .take_polled(&batch, || anyhow::bail!("disconnected"))
        .unwrap_err();
    assert_eq!(error.to_string(), "disconnected");
    assert!(held.join().unwrap());
    pipeline.drain()?;
    pipeline.prefetch(&pool, batch.clone());
    pipeline.drain()?;
    pipeline.prefetch(&pool, batch.clone());
    assert!(pipeline.take(&[[90; 16]])?.is_none());
    pipeline.prefetch(&pool, batch.clone());
    let values = pipeline.take(&batch)?.unwrap();
    assert_eq!(values.len(), 128 * 2048);
    for (row, &id) in values.as_chunks::<128>().0.iter().zip(rows.iter().cycle()) {
        assert_eq!(row.as_slice(), pack.row(TABLE, id)?);
    }
    pipeline.prefetch(&pool, vec![[ROWS; 16]]);
    assert!(pipeline.take(&[[ROWS; 16]]).is_err());
    pipeline.drain()?;
    pipeline.reader().begin([90; 16])?;
    assert_eq!(&pipeline.reader().finish()?[..128], pack.row(TABLE, 90)?);
    Ok(())
}
