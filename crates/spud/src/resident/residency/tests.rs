use super::*;

#[test]
fn long_prompt_prior_yields_to_committed_decode_routes() {
    let mut prompt = Heat::new();
    prompt.rows = 2048.;
    prompt.scores[0] = 2048.;
    prompt.scores[1] = 1024.;
    for (n, rolling, cap) in [(1023, true, 128.), (1024, false, 128.), (1024, true, 16.)] {
        let mut heat = prompt.clone();
        heat.cap_for_decode(n, rolling);
        assert_eq!(heat.rows, cap);
        assert_eq!(heat.scores[0], cap);
        assert_eq!(heat.scores[1], cap / 2.);
        heat.decode(&[[2; 12], [3; 12]], 2, 1);
        assert_eq!(heat.scores[2], 8.);
        assert_eq!(heat.scores[3], 0.);
    }
}

#[test]
fn mixed_reuse_keeps_selection_and_does_not_displace_exact_matches() {
    let widths = [8, 8, 12];
    let mut chosen = [(0, 8), (1, 8), (EXPERTS, 12), (2, 16), (2 * EXPERTS, 16)];
    let mut previous = vec![0; 3 * EXPERTS];
    previous[0] = 16;
    previous[1] = 8;
    previous[EXPERTS] = 8;
    previous[2] = 12;
    previous[2 * EXPERTS] = 12;
    retain_classes(&widths, &mut chosen, &previous);
    assert_eq!(
        chosen,
        [(0, 16), (1, 8), (EXPERTS, 8), (2, 12), (2 * EXPERTS, 16)]
    );
}

#[test]
fn mixed_slots_preserve_prefix_and_reuse_addresses() {
    let widths = [8, 8, 12, 16, 16];
    let p = slot_pattern(&widths);
    let all: Vec<_> = mixed_offsets(123, 3, &p).collect();
    let smaller: Vec<_> = mixed_offsets(123, 39, &p).collect();
    assert!(all.starts_with(&smaller));
    assert!(all.len() > (123 - 3) / 16);
    let mut end = 123;
    for (offset, len) in all {
        assert_eq!(offset + len, end);
        assert!(offset >= 3 && widths.contains(&len));
        end = offset;
    }
    assert!(mixed_offsets(3, 4, &p).next().is_none());
}

#[test]
fn hottest_that_fit_win_and_larger_classes_can_fill_in() {
    let ranked = [(2, 7), (2, 8), (0, 1), (0, 2), (1, 5)];
    assert_eq!(
        fit_classes(&[8, 12, 16], [16, 12, 8].into_iter(), &ranked),
        [(2 * EXPERTS + 7, 16), (1, 8), (2, 12)]
    );
    assert_eq!(
        fit_classes(&[8, 12, 16], [16, 16].into_iter(), &ranked),
        [(2 * EXPERTS + 7, 16), (2 * EXPERTS + 8, 16)]
    );
}

#[test]
fn rolling_horizon_keeps_the_prefix_and_advances_to_full_capacity() {
    let end = 70_001 + 32_768;
    for remaining in [32_768, 32_705, 513, 512, 1, 0] {
        let pos = end - remaining;
        assert_eq!(protected_end(end, remaining, false), end);
        let keep = protected_end(end, remaining, true);
        assert_eq!(keep, (pos + 512).min(end));
        assert!(keep.div_ceil(4) * 4 >= keep);
    }
}

#[test]
fn fresh_routes_outweigh_even_an_old_hot_expert() {
    let mut heat = Heat::new();
    assert!(!heat.seed(&vec![0; N]));
    let mut prior = vec![0; N];
    for layer in prior.as_chunks_mut::<EXPERTS>().0 {
        layer[..8].fill(1 << 20);
    }
    assert!(heat.seed(&prior));
    assert_eq!(heat.scores()[0][0], 32 * 256);
    let mut current = vec![vec![0; EXPERTS]; LAYERS];
    current[0][8] = 33;
    heat.observe(&current, 33);
    let scores = heat.scores();
    assert!(scores[0][8] > scores[0][0]);
    assert_eq!(scores[1][8], 0);
}

#[test]
fn workspace_prior_uses_committed_decode_hits_only() {
    let mut prior = DecodePrior::default();
    let mut heat = Heat::new();
    assert!(!prior.seed(&mut heat));
    let mut counts = vec![vec![0; EXPERTS]; LAYERS];
    for row in &mut counts {
        row[..8].fill(340);
    }
    heat.observe(&counts, 340);
    let mut decoded = heat.clone();
    decoded.cap();
    let mut route = [0u8; 12];
    route[4..].copy_from_slice(&[8, 9, 10, 11, 12, 13, 14, 15]);
    let routes = vec![route; LAYERS];
    for _ in 0..63 {
        decoded.decode(&routes, 1, 1);
    }
    prior.observe(&heat, &decoded);
    let mut seeded = Heat::new();
    assert!(!prior.seed(&mut seeded));
    decoded.decode(&routes, 1, 1);
    prior.observe(&heat, &decoded);
    assert!(prior.seed(&mut seeded));
    assert_eq!(seeded.scores()[0][0], 0);
    assert!(seeded.scores()[0][8] > 0);
    let early = seeded.project_layer(0, &counts[0], 70);
    seeded.observe(&counts, 70);
    assert_eq!(early.as_slice(), seeded.scores()[0]);
}

fn rolling_score(hits: u32, total: u64, resident: bool) -> u64 {
    priority::Policy::Rolling(DECODE_HISTORY).score(hits, total, 8, resident)
}
fn benefit(hits: u32, total: u64, remaining: usize, resident: bool) -> u64 {
    priority::Policy::Horizon(remaining).score(hits, total, 8, resident)
}

#[test]
fn mixed_reuse_credit_requires_an_exact_slot() {
    let total = DECODE_HISTORY * 8 * 256;
    let score = |size| rolling_score(256, total, reuse_credit(8, size));
    assert!(score(8) > rolling_score(400, total, false));
    assert!(score(12) < rolling_score(400, total, false));
    assert!(score(8) < rolling_score(520, total, false));
}

#[test]
fn rolling_refresh_requires_a_gain_to_replace_a_copy() {
    let total = 128 * 8 * 256;
    assert_eq!(rolling_score(0, total, true), 0);
    assert!(rolling_score(1, total, false) > 0);
    assert!(rolling_score(256, total, true) > rolling_score(511, total, false));
    assert!(rolling_score(256, total, true) < rolling_score(513, total, false));
}

#[test]
fn charge_new_fills_only_when_they_can_pay_back() {
    assert_eq!(benefit(1, 8 * 128, 128, false), 0);
    assert_eq!(benefit(1, 8 * 128, 129, false), 8);
    assert_eq!(benefit(1, 8 * 128, 1, true), 8);
    assert_eq!(benefit(0, 8 * 128, 512, true), 0);
    assert!(benefit(2, 8 * 128, 64, true) > benefit(3, 8 * 128, 64, false));
}

#[test]
fn new_suffix_and_retry_keep_separate_route_histories() {
    let mut heat = Heat::new();
    let mut totals = vec![vec![0u32; EXPERTS]; LAYERS];
    totals[0][42] = 2048;
    heat.observe(&totals, 4096);
    heat.cap();
    let mut retry = heat.clone();
    let mut status = [[0; 12]; LAYERS];
    for row in &mut status {
        row[4..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 255]);
    }
    heat.decode(&status, 1, 1);
    heat.restart_counts();
    totals[0][42] = 1;
    heat.observe(&totals, 1);
    assert_eq!(heat.scores()[39][255], 256);
    assert!(heat.scores()[0][42] > 64 * 256);
    retry.restart_counts();
    assert_eq!(retry.scores()[39][255], 0);
    assert_eq!(retry.scores()[0][42], 64 * 256);
}

#[test]
fn tile_history_uses_only_new_routes() {
    let mut heat = Heat::new();
    let mut totals = vec![vec![0u32; EXPERTS]; LAYERS];
    totals[0][255] = 40;
    heat.observe(&totals, 4096);
    totals[0][2] = 21;
    heat.observe(&totals, 4096);
    heat.observe(&totals, 2048);
    totals[1][15] = 7;
    heat.observe(&totals, 2048);
    let scores = heat.scores();
    assert_eq!(scores[0][255], 10 * 256);
    assert_eq!(scores[0][2], 21 * 128);
    assert_eq!(scores[1][15], 7 * 256);
    assert_eq!(scores[39][0], 0);
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_loan_boundaries_and_copy() -> Result<()> {
    let mut owners = Vec::new();
    let mut g = super::super::Gpu::open()?;
    let buf = g.alloc(2 * TRIPLE + 256)?;
    for delta in [0, 1, 7, 8, 15, 16, 63, 64] {
        let s = buf.part(0, 2 * TRIPLE + delta);
        let head = delta / 16 * 16;
        assert_eq!(slots(s, head).count(), 2);
        assert_eq!(slots(s, head + 1).count(), 1);
        assert_eq!(slots(s, s.size()).count(), 0);
        for slot in slots(s, head) {
            assert!(u64::from(slot).is_multiple_of(16));
            assert!(u64::from(slot) >= u64::from(buf) + head as u64);
            assert!(u64::from(slot) + TRIPLE as u64 <= u64::from(s) + s.size() as u64);
        }
    }
    let mut words = vec![];
    let mut expected = vec![0x55u8; buf.size()];
    buf.upload(&expected)?;
    for (i, slot) in slots(buf, 256).enumerate() {
        let mut start = buf.size() - (i + 1) * TRIPLE;
        words.push(u64::from(slot));
        let strides = if i == 0 {
            STRIDES
        } else {
            [98 * 4096, 110 * 4096, 144 * 4096]
        };
        for (m, len) in strides.into_iter().enumerate() {
            let (mut host, device) = super::super::Exchange::map(len / 4)?;
            for (j, x) in host.bytes().iter_mut().enumerate() {
                *x = (j * 31 + j / 4096 + m * 61 + i * 43) as u8;
            }
            expected[start..start + len].copy_from_slice(host.bytes());
            start += len;
            words.push(device.into());
            owners.push(host);
        }
        let [gate, up, down] = strides.map(|bytes| (bytes / 4096) as u64);
        words.push(gate | (up << 20) | (down << 40));
    }
    let list = g.alloc(words.len() * 8)?;
    list.upload(&words)?;
    g.grid(c"fill_loan", "fill_loan", [416, 2], 256, &mut [list.into()])?;
    let mut actual = vec![0u8; buf.size()];
    buf.read(&mut actual)?;
    assert!(actual == expected);
    Ok(())
}

#[test]
fn wide_heat_tracks_id_511_and_top_ten() {
    let mut m = spud_format::families::qwen4::spec(spud_format::graph::Features {
        mtp: false,
        vision: false,
    });
    m.ffn = spud_format::FfnSpec::MoE {
        num_experts: 512,
        top_k: 10,
        expert_intermediate: 2048,
        shared_expert: true,
    };
    let mut heat = Heat::for_model(&m);
    let mut counts = vec![0; m.expert_count()];
    counts[511] = 7;
    counts[512] = 1;
    assert!(heat.seed(&counts));
    let scores = heat.scores();
    assert_eq!(scores[0].len(), 512);
    assert_eq!(scores[0][511], 32 * 10 * 256);
    assert_eq!(scores[1][0], 32 * 10 * 256);
}
