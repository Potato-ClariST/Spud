//! Device-generated verifier jobs versus the ordinary host bucket list.
use super::*;
use crate::resident::gpu::RouteMailbox;
use std::cell::RefCell;

const EXPERTS: usize = 16;
const RESIDENT: usize = 8;
const INTER: usize = 256;
const TOP: usize = 3;
// Repeated IDs have different output ranks. Width five has a five-slot
// expert, plus singletons and masked jobs left behind by the duplicates.
const IDS: [[u16; TOP]; 5] = [[15, 0, 8], [0, 8, 9], [8, 2, 15], [3, 15, 8], [15, 8, 0]];

fn weights(
    g: &mut Gpu,
    enc: Encoding,
    k: usize,
    n: usize,
    seed: u32,
) -> Result<(Vec<u64>, HostWeights)> {
    let (data, _) = seeded(enc, k, n * EXPERTS, seed)?;
    let stride = data.len() / EXPERTS;
    let (local, far) = data.split_at(RESIDENT * stride);
    let vram = g.alloc(local.len())?;
    vram.upload(local)?;
    let mut host = HostWeights::new(far.len(), true)?;
    host.copy_from_slice(far);
    let mapped = host.device().context("missing mapped Nano weights")?;
    let mut ptrs = vec![];
    for slab in [vram, mapped] {
        for i in (0..slab.size()).step_by(stride) {
            ptrs.push(u64::from(slab.part(i, stride)));
        }
    }
    assert_eq!(ptrs.len(), EXPERTS);
    Ok((ptrs, host))
}

fn compare(g: &mut Gpu, ex: &moe_nc::Executor<'_>, rows: usize) -> Result<()> {
    let count = rows * TOP;
    ensure!(rows <= 5 && count <= EXPERTS && ex.table.direct());
    let ids: Vec<_> = IDS[..rows].iter().flatten().copied().collect();
    let mut rng = 0xc7ae_u64;
    let values: Vec<_> = (0..rows * LAT).map(|_| lcg(&mut rng) * 0.02).collect();
    let input = g.alloc(values.len() * 4)?;
    input.upload(&values)?;
    let output = g.alloc(values.len() * 4)?;
    let mut work = moe_nc::Work {
        verify: true,
        recorded: false,
        mailbox: &RefCell::new(RouteMailbox::new(count)?),
        ids: g.alloc(count * 2)?,
        weights: g.alloc(count * 4)?,
        x_q8: g.alloc(rows * (LAT / 32) * 36)?,
        inter_q8: g.alloc(count * (INTER / 32) * 36)?,
        branches: g.alloc(count * LAT * 4)?,
        slots: g.alloc(EXPERTS * 24 + count * 4)?,
    };
    work.ids.upload(
        &ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    work.weights.upload(&[0.5f32, 0.375, 0.125].repeat(rows))?;
    let mut expected = vec![0f32; rows * LAT];
    for recorded in [false, true] {
        work.recorded = recorded;
        work.x_q8.clear()?;
        work.inter_q8.clear()?;
        work.branches.upload(&vec![f32::NAN; count * LAT])?;
        work.slots.upload(&vec![0xffu8; work.slots.size()])?;
        output.upload(&vec![f32::NAN; rows * LAT])?;
        g.diagnostics.submissions = Some(Default::default());
        ex.prefill_grouped(g, input, output, rows, &work, None, &mut Default::default())?;
        let mut result = vec![0f32; rows * LAT];
        output.read(&mut result)?;
        let kernels = submitted(g)?;
        assert_eq!(kernels.iter().any(|k| k == "nc_verify_jobs"), recorded);
        if !recorded {
            ensure!(result.iter().any(|&v| v != 0.));
            expected = result;
            continue;
        }
        same(&expected, &result);
        // The listed jobs reserve one descriptor per rank, even for
        // duplicate IDs. Their slot indices follow in stable ID order.
        let mut actual = vec![0u32; count];
        work.slots.part(count * 24, count * 4).read(&mut actual)?;
        let mut order: Vec<_> = (0..count as u32).collect();
        order.sort_by_key(|&slot| ids[slot as usize]);
        assert_eq!(actual, order);
        let mut guard = vec![0u8; work.slots.size() - count * 28];
        work.slots.part(count * 28, guard.len()).read(&mut guard)?;
        ensure!(guard.iter().all(|&byte| byte == 0xff), "job list overflow");
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn nano_expert_recorded_matches_direct() -> Result<()> {
    for fmt in pairs(&FORMATS) {
        let mut g = Gpu::open_dense()?;
        g.policy.prompt16 = true;
        let (up_host, up) = weights(&mut g, fmt[0], LAT, INTER, 47)?;
        let (down_host, down) = weights(&mut g, fmt[1], INTER, LAT, 103)?;
        let table = moe_nc::ExpertTable {
            kernels: moe_nc::Kernels::new(fmt[0], fmt[1])?,
            cache: None,
            up_ptrs: g.alloc(EXPERTS * 8)?,
            down_ptrs: g.alloc(EXPERTS * 8)?,
            up_host,
            down_host,
            vram: RESIDENT,
            mapped: EXPERTS - RESIDENT,
            pageable: 0,
            up_bytes: fmt[0].bytes(&[LAT as u64, INTER as u64])? as usize,
            down_bytes: fmt[1].bytes(&[INTER as u64, LAT as u64])? as usize,
        };
        table.sync_ptrs()?;
        let ex = moe_nc::Executor {
            table: &table,
            mapped: &[up, down],
            pageable_up: &[],
            pageable_down: &[],
            lat: LAT,
            inter: INTER,
            top: TOP,
            clamp: 16.,
        };
        for rows in [2, 5] {
            eprintln!("Nano recorded {fmt:?} rows={rows}");
            compare(&mut g, &ex, rows)?;
        }
    }
    Ok(())
}
