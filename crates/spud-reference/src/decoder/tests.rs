use super::*;
#[test]
fn ple_near_zero() {
    for (score, expected) in [
        (-1e-8, 0.49975),
        (-0.0, 0.5),
        (0.0, 0.5),
        (1e-9, 0.50025),
        (1e-6, 0.50025),
        (4., 0.8807971),
    ] {
        assert!((ple_weight(score) - expected).abs() < 1e-7);
    }
}
#[test]
fn deterministic_top_eight() {
    let mut logits = [0.; 256];
    logits[200] = 2f32.ln();
    let r = route(&logits);
    assert_eq!(
        r.iter().map(|a| a.0).collect::<Vec<_>>(),
        [200, 0, 1, 2, 3, 4, 5, 6]
    );
    assert_eq!(r[0].1, 2. / 9.);
    assert_eq!(r[7].1, 1. / 9.);
}
#[test]
fn ngram_orders_have_independent_ranges() {
    let h = PleHash {
        multipliers: [3, 5, 7],
        offsets: std::array::from_fn(|i| 11 * i as u64),
        sizes: [11; 16],
    };
    let rows = addresses(&h, [2, 3, 4]);
    assert_eq!(rows[0], 9);
    assert_eq!(rows[8], 88 + (9 ^ 28) % 11);
    assert_eq!(rows[15] - rows[8], 77);
}
