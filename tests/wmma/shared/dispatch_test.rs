//! Standalone eligibility tests. No GPU, model files or nightly Rust needed.
#![allow(dead_code)]
#[derive(Clone, Copy)]
enum Argument {
    Buffer(u64),
    U32(u32),
    U64(u64),
}
#[path = "../../../crates/spud/kernels/shared/dispatch.rs"]
mod dispatch;
use Argument::{Buffer as P, U32 as U};
use dispatch::{Op, Rule, Shape, classify};

#[test]
fn projection_tiles_redistribute_work_without_a_row_or_token_tail() {
    let q8 = Rule {
        group: "q8",
        symbol: c"sp_proj_q8_stream",
        op: Op::Q8,
        shapes: &[(3072, 4096)],
        range: [257, 8192],
        tile: Some([64, 512]),
        threads: 256,
        full: false,
        image: 0,
    };
    for n in [128u32, 256, 257, 511, 512, 513, 1024, 1025, 8191, 8192] {
        let args = [P(128), P(256), P(16), U(4096), U(3072), U(n), U(0)];
        let grid = [64, n.div_ceil(256) as usize];
        let s = classify(c"p16_q8_4", grid, 128, &args).unwrap();
        assert_eq!(q8.accepts(s), n >= 257);
        assert_eq!(q8.grid(s, grid), [64, n.div_ceil(512) as usize]);
        assert!(classify(c"p16_q8_4", grid, 256, &args).is_none());
        assert!(classify(c"p16_q8_tail", grid, 128, &args).is_none());
        let mut invalid = args;
        invalid[6] = U(512);
        assert!(classify(c"p16_q8_4", grid, 128, &invalid).is_none());
        invalid = args;
        invalid[1] = P(8);
        assert!(classify(c"p16_q8_4", grid, 128, &invalid).is_none());
    }
}

#[test]
fn full_kernels_cannot_cover_a_truncated_panel() {
    let rule = Rule {
        group: "iq",
        symbol: c"iqd_half_10_full",
        op: Op::Iq3Xxs,
        shapes: &[(6656, 19968)],
        range: [128, 8192],
        tile: Some([64, 512]),
        threads: 256,
        full: true,
        image: 0,
    };
    for n in 1u32..=8193 {
        let args = [P(128), P(256), P(16), U(19968), U(6656), U(n), U(0)];
        let grid = [312, n.div_ceil(512) as usize];
        assert!(classify(c"p16_any_10_short", grid, 256, &args).is_none());
        let s = classify(c"p16_any_10", grid, 256, &args);
        assert_eq!(s.is_some_and(|m| rule.accepts(m)), n % 512 == 0);
        if n % 512 != 0 {
            assert!(classify(c"p16_any_10", [312, (n / 512) as usize], 256, &args).is_none());
        }
    }
}

#[test]
fn norm_requires_a_consistent_injection_and_d4_pitch() {
    for n in [128usize, 473, 768, 895] {
        let original = [
            P(64),
            P(16),
            P(32),
            P(16),
            P(24),
            P(64),
            U(2048),
            U(1),
            U(n as u32 + 64),
        ];
        let norm = |a: &[Argument]| classify(c"norm_pack_prompt", [4 * n, 1], 256, a);
        assert_eq!(norm(&original).unwrap().op, Op::NormInject);
        let mut args = original;
        args[2] = P(0);
        assert!(norm(&args).is_none());
        args[1] = P(0);
        assert_eq!(norm(&args).unwrap().op, Op::NormPlain);
        args[8] = U(n as u32);
        assert!(norm(&args).is_none());
        args = original;
        args[7] = U(2);
        assert!(norm(&args).is_none());
    }
}

#[test]
fn causal_boundary_and_kv_state_must_match() {
    for start in [0usize, 1, 2047, 2048, 2050, 2051, 65536] {
        let dense = 2051usize.saturating_sub(start).min(512) as u32;
        let mut args = [P(16), P(64), P(4), U(start as u32 + 1), U(dense), P(24)];
        let select = |a: &[Argument]| classify(c"gqa8_tile_fast", [2, 512], 32, a);
        assert_eq!(
            select(&args).unwrap().op,
            if dense == 0 { Op::Sparse } else { Op::Causal }
        );
        args[4] = U(dense + 1);
        assert!(select(&args).is_none());
    }
}

#[test]
fn unsupported_types_and_layouts_delegate_to_the_original() {
    for name in [
        c"mmvq_q8",
        c"p16_q6",
        c"p16_iq4",
        c"p16_glu_pack",
        c"p16_any_10_short",
    ] {
        assert!(
            classify(
                name,
                [64, 1],
                256,
                &[P(64), P(128), P(16), U(4096), U(4096), U(512), U(0)]
            )
            .is_none()
        );
    }
    let args = [P(64), P(128), U(2048), U(2048), U(512)];
    assert_eq!(
        classify(c"p16_pack", [512, 1], 256, &args).unwrap(),
        Shape {
            op: Op::Pack,
            k: 2048,
            rows: 0,
            tokens: 512
        }
    );
    assert!(classify(c"p16_pack", [511, 1], 256, &args).is_none());
    assert!(classify(c"p16_pack", [512, 1], 128, &args).is_none());
}

#[test]
fn attention_rejects_bad_head_groups_splits_and_position_wrap() {
    for (sym, kv, d) in [(c"op_attn_128", 2, 128), (c"op_attn_256", 1, 256)] {
        for n in [128u32, 129, 511, 1024, 8191, 8192] {
            let dense = [
                P(128),
                P(64),
                P(256),
                P(96),
                U(8192),
                U(2048),
                U(1),
                U(n),
                U(kv * 16),
                U(kv),
                U(0x3d800000),
                U(0),
            ];
            let op =
                |args: &[Argument]| classify(sym, [kv as usize, n.div_ceil(4) as usize], 128, args);
            assert_eq!(
                op(&dense),
                Some(Shape {
                    op: Op::DenseKv,
                    k: d,
                    rows: kv,
                    tokens: n
                })
            );
            for (i, arg) in [
                (0, P(8)),
                (1, P(0)),
                (4, U(u32::MAX)),
                (4, U(262144)),
                (6, U(2)),
                (8, U(kv * 8)),
                (9, U(0)),
                (9, U(u32::MAX)),
                (10, U(f32::NAN.to_bits())),
                (11, U((-1.0f32).to_bits())),
            ] {
                let mut bad = dense;
                bad[i] = arg;
                assert!(op(&bad).is_none());
            }
        }
    }
    let args = [
        P(64),
        P(64),
        P(256),
        P(512),
        P(1024),
        U(65536),
        U(2048),
        U(1),
        U(256),
        U(16),
        U(1),
        U(0x3d800000),
    ];
    let op = |args: &[Argument]| classify(c"op_sparse_wave_256", [1, 256], 32, args);
    assert_eq!(op(&args).unwrap().op, Op::ListedKv);
    for (i, arg) in [
        (3, P(0)),
        (6, U(0)),
        (6, U(4096)),
        (7, U(2)),
        (8, U(255)),
        (9, U(32)),
    ] {
        let mut bad = args;
        bad[i] = arg;
        assert!(op(&bad).is_none());
    }
}

#[test]
fn listed_splits_preserve_the_original_partial_grid_and_exclude_verification() {
    for n in 0u32..=128 {
        let parts = 128 / n.max(1);
        let args = [
            P(64),
            P(64),
            P(256),
            P(512),
            P(1024),
            U(65536),
            U(2048),
            U(parts),
            U(n),
            U(16),
            U(1),
            U(0x3d800000),
        ];
        let op = |a: &[Argument], x| classify(c"op_sparse_wave_256", [x, n as usize], 32, a);
        let x = parts as usize;
        let selected = op(&args, x).filter(|s| s.op == Op::SplitKv);
        if !(17..=64).contains(&n) {
            assert!(selected.is_none());
            continue;
        }
        assert_eq!(
            selected,
            Some(Shape {
                op: Op::SplitKv,
                k: 256,
                rows: 1,
                tokens: n
            })
        );
        assert!(op(&args, x + 1).is_none());
        for (i, arg) in [
            (0, P(16)),
            (1, P(3)),
            (2, P(0)),
            (3, P(2)),
            (4, P(2)),
            (5, U(262144 - n + 1)),
            (6, U(2047)),
            (7, U(0)),
            (9, U(8)),
            (10, U(0)),
            (11, U(0.125_f32.to_bits())),
        ] {
            let mut bad = args;
            bad[i] = arg;
            assert!(op(&bad, x).is_none());
        }
        let mut bad = args;
        bad[7] = U(parts + 1);
        assert!(op(&bad, x + 1).is_none());
    }
}

#[test]
fn vector_norm_gain_requires_f4_alignment() {
    let mut args = [P(64), P(16), P(256), U(6656), U(1024), U(0), U(0)];
    let choose = |a: &[Argument]| classify(c"p16_norm_pack", [1024, 1], 256, a);
    assert_eq!(choose(&args).unwrap().op, Op::NormHalf);
    for ptr in [0, 4, 8, 12] {
        args[1] = P(ptr);
        assert!(choose(&args).is_none());
    }
}

#[test]
fn paired_d4_launch_never_matches_single_token_or_wrong_pitch() {
    for n in 1u32..=256 {
        let mut args = [
            P(128),
            P(256),
            P(16),
            P(512),
            P(1024),
            U(2048),
            U(256),
            U(n),
            U(n + 64),
        ];
        let op =
            |args: &[Argument]| classify(c"si8p_short", [16, n.div_ceil(64) as usize], 128, args);
        assert_eq!(op(&args).is_some(), (9..=128).contains(&n));
        args[8] = U(n);
        assert!(op(&args).is_none());
    }
}
