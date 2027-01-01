use super::*;

#[test]
fn grouped_lookahead_matches_next_call() {
    for tile in [128usize, 513, 4096, 4608, 8192] {
        for width in 1..=4 {
            for remaining in 0..=(tile * 5) {
                let mut expected = remaining.min(tile);
                for _ in 1..width {
                    let next = (remaining - expected).min(tile);
                    if next < 128 {
                        break;
                    }
                    expected += next;
                }
                assert_eq!(lookahead(remaining, tile, width), expected);
            }
        }
    }
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_prefill_storage() -> Result<()> {
    let mut g = Gpu::open()?;
    let t = 129;
    let stride = plan::KvValue::Q8.row_bytes();
    let end = 301;
    let offset = (end * stride).next_multiple_of(4096);
    let largest = t * 8192 * 4;
    let scratch = g.alloc(t * (2 * 8 * 2048 + 8 * 1028) * 4)?;
    let kv = (0..10)
        .map(|_| g.alloc(offset + largest * 3 / 2))
        .collect::<Result<Vec<_>>>()?;
    let build = |end, space| Group::layout(t, end, stride, &kv, space, 2);
    assert!(build(end + largest / stride, scratch).is_none());
    // The fourth tile needs all ten large tails. The smaller groups still fit.
    assert!(Group::layout(t, end, stride, &kv[..9], scratch, 4).is_none());
    assert!(Group::layout(t, end, stride, &kv[..9], scratch, 3).is_some());
    assert!(build(end, scratch.part(0, scratch.size() - 4)).is_none());
    for count in 2..=4 {
        let p = Group::layout(t, end, stride, &kv, scratch, count).unwrap();
        assert_eq!(p.width(), count);
        let mut spans = vec![p.routed, p.output];
        if count > 2 {
            spans.push(p.spill);
        }
        for tile in p.tiles {
            for s in [
                tile.streams,
                tile.code,
                tile.input,
                tile.gate,
                tile.shared,
                tile.mix,
                tile.packed,
            ] {
                let a = u64::from(s);
                assert!(kv.iter().any(|&k| a >= u64::from(k) + offset as u64
                    && a + s.size() as u64 <= u64::from(k) + k.size() as u64));
                spans.push(s);
            }
            spans.push(tile.exchange.0);
            if let Some(tail) = tile.exchange.1 {
                spans.push(tail);
                assert_eq!(tail.size(), largest);
                assert_eq!(tile.exchange.0.size(), largest);
            }
        }
        spans.sort_by_key(|s| u64::from(*s));
        for w in spans.windows(2) {
            assert!(u64::from(w[0]) + w[0].size() as u64 <= u64::from(w[1]));
        }
    }
    Ok(())
}
