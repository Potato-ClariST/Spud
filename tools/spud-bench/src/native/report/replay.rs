use super::*;
use std::cmp::Reverse;
const TRIPLE: u64 = 416 * 4096;
const CAP: u64 = 12 << 30;
fn permanent(scores: &[Vec<u64>], count: usize) -> (Vec<[bool; 256]>, usize) {
    let mut active = vec![[false; 256]; 40];
    let mut swaps = 0;
    for (l, s) in scores.iter().enumerate() {
        let first = count.saturating_sub(l).div_ceil(40);
        active[l][..first].fill(true);
        let mut cold = (0..first).collect::<Vec<_>>();
        let mut hot = (first..256).collect::<Vec<_>>();
        cold.sort_by_key(|&i| s[i]);
        hot.sort_by_key(|&i| Reverse(s[i]));
        for (a, b) in cold.into_iter().zip(hot) {
            if s[a] >= s[b] {
                break;
            }
            active[l][a] = false;
            active[l][b] = true;
            swaps += 1;
        }
    }
    (active, swaps)
}
pub(super) fn run(d: &Value) -> Result<Vec<Value>> {
    let scores: Vec<Vec<u64>> = serde_json::from_value(d["scores"].clone())?;
    let routes: Vec<[u8; 8]> = serde_json::from_value(d["routes"].clone())?;
    let prompt = number(d, "prompt")?;
    let gpu = number(d, "gpu_bytes")?;
    ensure!(
        d["ctx"] == 262144
            && d["outputs"] == 512
            && matches!(prompt, 131072 | 261632)
            && d["tile"] == 4096
            && d["experts"] == 3270
            && (1..=CAP).contains(&gpu)
            && scores.len() == 40
            && scores.iter().all(|r| r.len() == 256)
            && routes.len() == 40 * 511
            && routes
                .iter()
                .all(|r| r.iter().enumerate().all(|(i, v)| !r[..i].contains(v))),
        "expected complete reference routes"
    );
    let unused = 262144 - prompt - 512;
    let fixed = 471 + 10 * (unused * 128 / TRIPLE);
    let mut ranked = vec![];
    for (layer, s) in scores.iter().enumerate() {
        for (i, &v) in s.iter().enumerate() {
            if v != 0 {
                ranked.push((Reverse(v), layer, i))
            }
        }
    }
    ranked.sort();
    let mut rows = vec![];
    for (format, width) in [("q8/q8", 1088), ("q8/4", 832), ("4/4", 576)] {
        let saved = 10 * 262144 * (1088 - width);
        let tail = 10 * (unused * width / TRIPLE);
        for (policy, space) in [
            ("fixed", 0),
            ("reinvest", saved),
            ("cap", CAP - gpu + saved),
        ] {
            if saved == 0 && policy == "reinvest" {
                continue;
            }
            let count = 3270 + space / TRIPLE;
            ensure!(count <= 10240 && gpu >= saved, "invalid allocation");
            let (mut active, swaps) = permanent(&scores, count as usize);
            let mut fills = 0;
            for &(_, l, i) in &ranked {
                if fills == fixed + tail {
                    break;
                }
                if !active[l][i] {
                    active[l][i] = true;
                    fills += 1
                }
            }
            let misses = routes
                .iter()
                .enumerate()
                .map(|(j, r)| r.iter().filter(|&&i| !active[j % 40][i as usize]).count())
                .sum::<usize>();
            if saved == 0 && policy == "fixed" {
                ensure!(
                    d["misses"] == misses && d["replicas"] == fills,
                    "replay differs from live Q8/Q8 counters"
                )
            }
            rows.push(json!({"prompt":prompt,"outputs":512,"kv":format,"placement":policy,"permanent":count,"swaps":swaps,
                "kv_slots":tail,"fills":fills,"net_slots":(count+fills-3270) as i64-number(d,"replicas")? as i64,
                "gpu_bytes":gpu-saved+(count-3270)*TRIPLE,"mapped_routes":misses,"mapped_mb_step":misses as f64*TRIPLE as f64/511./1e6}));
        }
    }
    Ok(rows)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_layer_and_ties() {
        let mut s = vec![vec![0; 256]; 40];
        s[0][3] = 10;
        s[0][4] = 10;
        s[1][1] = 5;
        s[1][0] = 5;
        let (active, n) = permanent(&s, 41);
        assert_eq!(n, 2);
        assert!(active[0][3] && active[0][4] && active[1][0]);
    }
}
