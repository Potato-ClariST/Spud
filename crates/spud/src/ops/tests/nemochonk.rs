//! Level-1 GPU operator qualification for NemoChonk operators against scalar FP64 oracles.
use super::super::*;
use crate::resident::gpu::HostWeights;

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn device_route_promotions_publish_exact_mixed_pairs() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let (ub, db) = (4096 + 16, 8192 + 32);
    let mut host = [
        HostWeights::new(ub * 3, true)?,
        HostWeights::new(db * 3, true)?,
    ];
    for (j, w) in host.iter_mut().enumerate() {
        for (i, v) in w.iter_mut().enumerate() {
            *v = (i * 97 + i / 17 + j) as u8;
        }
    }
    let (u, d) = (g.alloc(ub)?, g.alloc(db)?);
    let addresses = |j: usize, n: usize| {
        (0..3)
            .map(|i| u64::from(host[j].device().unwrap().part(i * n, n)))
            .collect::<Vec<_>>()
    };
    let (home_up, home_down) = (addresses(0, ub), addresses(1, db));
    let (mut up, mut down) = (home_up.clone(), home_down.clone());
    up[0] = u.into();
    down[0] = d.into();
    let mut cache = moe_nc::Cache::new(&up, &down, 1, 1).unwrap();
    cache.backing(&host, 1, ub, db)?;
    let mut t = moe_nc::ExpertTable {
        kernels: moe_nc::Kernels::new(Encoding::IQ2_S, Encoding::IQ3_XXS)?,
        cache: Some(cache),
        up_ptrs: g.alloc(24)?,
        down_ptrs: g.alloc(24)?,
        up_host: up,
        down_host: down,
        vram: 1,
        mapped: 2,
        pageable: 0,
        up_bytes: ub,
        down_bytes: db,
    };
    t.sync_ptrs()?;
    let loan = (g.alloc(ub)?, g.alloc(db)?);
    t.lend(loan);
    // Use the same slot for two logical IDs before returning the loan.
    for (turn, id) in [1, 2, 0, 1].into_iter().enumerate() {
        let step = turn as u32 * 12 + 1;
        assert!(!t.promote(&g, &[id], step, false)?);
        assert!(t.promote(&g, &[id], step + 1, false)?);
        let id = id as usize;
        for (idx, ptrs, expected, size) in [
            (0, t.up_ptrs, &t.up_host, ub),
            (1, t.down_ptrs, &t.down_host, db),
        ] {
            let mut actual = [0u64; 3];
            ptrs.read(&mut actual)?;
            assert_eq!(actual.as_slice(), expected.as_slice());
            let mut bytes = vec![0u8; size];
            /* SAFETY: retained expert slab or synthetic range in layout tests. */
            unsafe { Span::from_addr(actual[id], size) }.read(&mut bytes)?;
            assert_eq!(bytes[..], host[idx][id * size..(id + 1) * size]);
        }
    }
    t.recall()?;
    assert_eq!(
        t.up_host
            .iter()
            .filter(|&&addr| addr == u64::from(u))
            .count(),
        1
    );
    for i in 0..3 {
        if t.up_host[i] != u64::from(u) {
            assert_eq!((t.up_host[i], t.down_host[i]), (home_up[i], home_down[i]));
        }
    }
    Ok(())
}

fn rel_l2(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected) {
        assert!(a.is_finite(), "non-finite output {a}");
        let d = a as f64 - e;
        num += d * d;
        den += e * e;
    }
    (num / den.max(1e-30)).sqrt()
}

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    u * 2.0 - 1.0
}

fn rms_norm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let var = x.iter().map(|v| v * v).sum::<f64>() / n as f64 + eps;
    let inv = 1.0 / var.sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn nemochonk_level1_hc_act_ln() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let mut rng = 0x51a7_cafe_1234_5678u64;
    // 1. Relu2TanhClamp(16.0) including tail and NaN propagation.
    let vals: Vec<f32> = (0..131)
        .map(|i| match i {
            0 => -5.0,
            1 => 0.0,
            2 => 5.0,
            3 => 30.0,
            4 => 100.0,
            5 => f32::NAN,
            _ => lcg(&mut rng) * 20.0,
        })
        .collect();
    let sp = g.alloc(vals.len() * 4)?;
    sp.upload(&vals)?;
    act::apply(&g, sp, vals.len(), act::Op::Relu2TanhClamp(16.0))?;
    let mut out = vec![0f32; vals.len()];
    sp.read(&mut out)?;
    assert!(out[5].is_nan());
    for (i, (&x, &y)) in vals.iter().zip(&out).enumerate() {
        if i == 5 {
            continue;
        }
        let e = if x <= 0.0 {
            0.0
        } else {
            let v = 16.0 * (x as f64 / 16.0).tanh();
            v * v
        };
        let err = (y as f64 - e).abs() / e.abs().max(1.0);
        assert!(err < 1e-5, "relu2_tanh mismatch at {i}: {y} vs {e}");
    }

    // 2. LayerNorm with bias on unaligned width 65 and 128.
    for k in [65usize, 128] {
        let rows = 3usize;
        let x: Vec<f32> = (0..rows * k).map(|_| lcg(&mut rng) * 3.0).collect();
        let w: Vec<f32> = (0..k).map(|_| lcg(&mut rng) + 1.0).collect();
        let b: Vec<f32> = (0..k).map(|_| lcg(&mut rng) * 0.5).collect();
        let (sx, sw, sb, sy) = (
            g.alloc(x.len() * 4)?,
            g.alloc(k * 4)?,
            g.alloc(k * 4)?,
            g.alloc(x.len() * 4)?,
        );
        sx.upload(&x)?;
        sw.upload(&w)?;
        sb.upload(&b)?;
        norm::Norm {
            eps: 1e-6,
            offset: 0.0,
            layer: true,
        }
        .apply_bias(&g, k, rows, sx, Some(sw), Some(sb), sy)?;
        let mut got = vec![0f32; x.len()];
        sy.read(&mut got)?;
        let mut exp = Vec::with_capacity(x.len());
        for r in 0..rows {
            let row = &x[r * k..(r + 1) * k];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / k as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / k as f64 + 1e-6;
            let inv = 1.0 / var.sqrt();
            for j in 0..k {
                exp.push((row[j] as f64 - mean) * inv * w[j] as f64 + b[j] as f64);
            }
        }
        let r = rel_l2(&got, &exp);
        assert!(r <= 1e-5, "layernorm_bias k={k} rel_l2={r}");
    }

    // 3. 3-stream Hyper-Connections broadcast, read_norm, write (verify non-symmetric mix order!).
    for h in [65usize, 256] {
        let rows = 5usize;
        let x: Vec<f32> = (0..rows * h).map(|_| lcg(&mut rng)).collect();
        let u: Vec<f32> = (0..rows * h).map(|_| lcg(&mut rng) * 0.5).collect();
        let wr: Vec<f32> = vec![0.2, -0.3, 0.7];
        let ww: Vec<f32> = vec![0.1, 0.4, -0.2];
        let mix: Vec<f32> = vec![0.9, 0.1, -0.05, 0.02, 0.85, 0.13, -0.04, 0.07, 0.92];
        let gain: Vec<f32> = (0..h).map(|_| lcg(&mut rng) + 1.0).collect();

        let sx = g.alloc(x.len() * 4)?;
        let su = g.alloc(u.len() * 4)?;
        let ss = g.alloc(rows * 3 * h * 4)?;
        let so = g.alloc(rows * h * 4)?;
        let swr = g.alloc(12)?;
        let sww = g.alloc(12)?;
        let smix = g.alloc(36)?;
        let sgain = g.alloc(h * 4)?;
        sx.upload(&x)?;
        su.upload(&u)?;
        swr.upload(&wr)?;
        sww.upload(&ww)?;
        smix.upload(&mix)?;
        sgain.upload(&gain)?;

        hc::broadcast(&g, sx, ss, h, rows)?;
        hc::write(&g, ss, smix, sww, su, h, rows)?;
        hc::read_norm(&g, ss, swr, Some(sgain), so, h, rows, 1e-5)?;
        let mut got_s = vec![0f32; rows * 3 * h];
        let mut got_o = vec![0f32; rows * h];
        ss.read(&mut got_s)?;
        so.read(&mut got_o)?;

        let mut exp_s = vec![0.0f64; rows * 3 * h];
        let mut exp_o = vec![0.0f64; rows * h];
        let gain64: Vec<f64> = gain.iter().map(|&v| v as f64).collect();
        for r in 0..rows {
            let mut sum = vec![0.0f64; h];
            for j in 0..h {
                let s0 = x[r * h + j] as f64;
                let s1 = s0;
                let s2 = s0;
                let uv = u[r * h + j] as f64;
                for a in 0..3 {
                    let nv = mix[a * 3] as f64 * s0
                        + mix[a * 3 + 1] as f64 * s1
                        + mix[a * 3 + 2] as f64 * s2
                        + ww[a] as f64 * uv;
                    exp_s[(r * 3 + a) * h + j] = nv;
                    sum[j] += wr[a] as f64 * nv;
                }
            }
            let nr = rms_norm_f64(&sum, &gain64, 1e-5);
            exp_o[r * h..(r + 1) * h].copy_from_slice(&nr);
        }
        assert!(rel_l2(&got_s, &exp_s) <= 1e-5, "hc_write h={h}");
        assert!(rel_l2(&got_o, &exp_o) <= 1e-5, "hc_read_norm h={h}");
    }
    eprintln!("PASS nemochonk_level1_hc_act_ln");
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn nemochonk_level1_gdp_and_rollback() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let mut rng = 0x9988_7766_5544_3322u64;
    let heads = 4usize; // smaller head count for fast exact oracle check; identical DK=128, DV=64, R=3
    let rows = 17usize;
    let dk = gdp::DK;
    let dv = gdp::DV;
    let r = gdp::R;
    let d_tot = heads * dk;
    let k_tot = r * d_tot;
    let v_tot = r * heads * dv;
    let c = d_tot + k_tot + v_tot;

    let q_in: Vec<f32> = (0..rows * d_tot).map(|_| lcg(&mut rng) * 0.3).collect();
    let k_in: Vec<f32> = (0..rows * k_tot).map(|_| lcg(&mut rng) * 0.3).collect();
    let v_in: Vec<f32> = (0..rows * v_tot).map(|_| lcg(&mut rng) * 0.3).collect();
    let conv_w: Vec<f32> = (0..c * 4).map(|_| lcg(&mut rng) * 0.4).collect();
    let alpha: Vec<f32> = (0..rows * heads).map(|_| lcg(&mut rng)).collect();
    let dt_bias: Vec<f32> = (0..heads).map(|_| lcg(&mut rng) * 0.5).collect();
    let ssm_a: Vec<f32> = (0..heads).map(|_| -(lcg(&mut rng).abs() + 0.1)).collect();
    let beta_in: Vec<f32> = (0..rows * r * heads).map(|_| lcg(&mut rng)).collect();
    let gate_in: Vec<f32> = (0..rows * heads * dv).map(|_| lcg(&mut rng)).collect();
    let norm_w: Vec<f32> = (0..heads * dv).map(|_| lcg(&mut rng) + 1.0).collect();

    let st = gdp::State {
        live_s: g.alloc(heads * dk * dv * 4)?,
        next_s: g.alloc(heads * dk * dv * 4)?,
        live_conv: g.alloc(3 * c * 4)?,
        next_conv: g.alloc(3 * c * 4)?,
        s_floats: heads * dk * dv,
        conv_floats: 3 * c,
    };
    st.live_s.clear()?;
    st.live_conv.clear()?;
    let buf = gdp::Buffers {
        q_conv: g.alloc(rows * d_tot * 4)?,
        k_conv: g.alloc(rows * k_tot * 4)?,
        v_conv: g.alloc(rows * v_tot * 4)?,
        g: g.alloc(rows * heads * 4)?,
        beta: g.alloc(rows * r * heads * 4)?,
        raw_out: g.alloc(rows * heads * dv * 4)?,
    };
    let (sq, sk, sv, scw) = (
        g.alloc(q_in.len() * 4)?,
        g.alloc(k_in.len() * 4)?,
        g.alloc(v_in.len() * 4)?,
        g.alloc(conv_w.len() * 4)?,
    );
    let (sa, sdt, ssma, sb, sgate, snw, sout) = (
        g.alloc(alpha.len() * 4)?,
        g.alloc(heads * 4)?,
        g.alloc(heads * 4)?,
        g.alloc(beta_in.len() * 4)?,
        g.alloc(gate_in.len() * 4)?,
        g.alloc(norm_w.len() * 4)?,
        g.alloc(gate_in.len() * 4)?,
    );
    sq.upload(&q_in)?;
    sk.upload(&k_in)?;
    sv.upload(&v_in)?;
    scw.upload(&conv_w)?;
    sa.upload(&alpha)?;
    sdt.upload(&dt_bias)?;
    ssma.upload(&ssm_a)?;
    sb.upload(&beta_in)?;
    sgate.upload(&gate_in)?;
    snw.upload(&norm_w)?;

    sa.floats(0, 1).upload(&[f32::NAN])?;
    gdp::gates(&g, sa, sdt, ssma, sb, buf.g, buf.beta, heads, rows, -0.5)?;
    let mut bad = [0f32; 1];
    buf.g.floats(0, 1).read(&mut bad)?;
    assert!(bad[0].is_nan());
    sa.upload(&alpha)?;
    // Run full tiled prefill (17 rows)
    gdp::conv_prep(&g, sq, sk, sv, st, scw, &buf, heads, rows)?;
    gdp::gates(&g, sa, sdt, ssma, sb, buf.g, buf.beta, heads, rows, 0.0)?;
    gdp::scan(&g, st, &buf, heads, rows)?;
    gdp::out_norm(&g, buf.raw_out, sgate, snw, sout, heads, rows, 1e-5)?;
    let mut prefill_out = vec![0f32; rows * heads * dv];
    let mut prefill_s = vec![0f32; heads * dk * dv];
    let mut prefill_c = vec![0f32; 3 * c];
    sout.read(&mut prefill_out)?;
    st.next_s.read(&mut prefill_s)?;
    st.next_conv.read(&mut prefill_c)?;

    // Verify non-destructive rollback: live_s & live_conv must still be all zeros!
    let mut live_check = vec![1f32; heads * dk * dv];
    st.live_s.read(&mut live_check)?;
    assert!(live_check.iter().all(|&v| v == 0.0));

    let versions = gdp::State {
        next_s: g.alloc(5 * st.s_floats * 4)?,
        next_conv: g.alloc(5 * st.conv_floats * 4)?,
        ..st
    };
    gdp::conv_prep(&g, sq, sk, sv, versions, scw, &buf, heads, 5)?;
    gdp::scan(&g, versions, &buf, heads, 5)?;
    // Sequential 1-row steps with commit must match 17-row prefill!
    let table = g.alloc(40)?;
    gdp::descriptors(table, &[st])?;
    let mut seq_out = vec![0f32; rows * heads * dv];
    for row in 0..rows {
        let q1 = sq.floats(row * d_tot, d_tot);
        let k1 = sk.floats(row * k_tot, k_tot);
        let v1 = sv.floats(row * v_tot, v_tot);
        let a1 = sa.floats(row * heads, heads);
        let b1 = sb.floats(row * r * heads, r * heads);
        let gt1 = sgate.floats(row * heads * dv, heads * dv);
        let o1 = sout.floats(row * heads * dv, heads * dv);
        gdp::conv_prep(&g, q1, k1, v1, st, scw, &buf, heads, 1)?;
        gdp::gates(&g, a1, sdt, ssma, b1, buf.g, buf.beta, heads, 1, 0.0)?;
        gdp::scan(&g, st, &buf, heads, 1)?;
        gdp::out_norm(&g, buf.raw_out, gt1, snw, o1, heads, 1, 1e-5)?;
        gdp::commit(&g, table, 1)?;
        if row < 5 {
            for (live, batch) in [
                (st.live_s, versions.next_s),
                (st.live_conv, versions.next_conv),
            ] {
                let mut lhs = vec![0u8; live.size()];
                let mut rhs = lhs.clone();
                live.read(&mut lhs)?;
                batch.part(row * live.size(), live.size()).read(&mut rhs)?;
                assert!(lhs == rhs, "incorrect GDP prefix {row}");
            }
        }
        o1.read(&mut seq_out[row * heads * dv..(row + 1) * heads * dv])?;
    }
    let mut seq_s = vec![0f32; heads * dk * dv];
    st.live_s.read(&mut seq_s)?;
    let seq_s64: Vec<f64> = seq_s.iter().map(|&v| v as f64).collect();
    let seq_o64: Vec<f64> = seq_out.iter().map(|&v| v as f64).collect();
    assert!(
        rel_l2(&prefill_s, &seq_s64) <= 1e-6,
        "gdp state seq vs prefill"
    );
    assert!(
        rel_l2(&prefill_out, &seq_o64) <= 1e-6,
        "gdp out seq vs prefill"
    );

    // Independent scalar FP64 oracle
    let mut s_f64 = vec![0.0f64; heads * dk * dv];
    let mut c_f64 = vec![0.0f64; 3 * c];
    let mut exp_out = vec![0.0f64; rows * heads * dv];
    let silu = |x: f64| x / (1.0 + (-x).exp());
    let softplus = |x: f64| if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    let scale = 1.0 / (dk as f64).sqrt();
    for row in 0..rows {
        let mut xrow = vec![0.0f64; c];
        for i in 0..d_tot {
            xrow[i] = q_in[row * d_tot + i] as f64;
        }
        for i in 0..k_tot {
            xrow[d_tot + i] = k_in[row * k_tot + i] as f64;
        }
        for i in 0..v_tot {
            xrow[d_tot + k_tot + i] = v_in[row * v_tot + i] as f64;
        }
        let mut mixed = vec![0.0f64; c];
        for ch in 0..c {
            let acc = c_f64[ch] * conv_w[ch * 4] as f64
                + c_f64[c + ch] * conv_w[ch * 4 + 1] as f64
                + c_f64[2 * c + ch] * conv_w[ch * 4 + 2] as f64
                + xrow[ch] * conv_w[ch * 4 + 3] as f64;
            mixed[ch] = silu(acc);
        }
        c_f64.copy_within(c..3 * c, 0);
        c_f64[2 * c..3 * c].copy_from_slice(&xrow);
        for h in 0..heads {
            let dec = (softplus(alpha[row * heads + h] as f64 + dt_bias[h] as f64)
                * ssm_a[h] as f64)
                .exp();
            let sb_off = h * dk * dv;
            for v in &mut s_f64[sb_off..sb_off + dk * dv] {
                *v *= dec;
            }
            let l2 = |sl: &[f64]| {
                let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                sl.iter().map(|v| v * inv).collect::<Vec<_>>()
            };
            let qh = l2(&mixed[h * dk..(h + 1) * dk]);
            for step in 0..r {
                let ks = d_tot + (step * heads + h) * dk;
                let vs = d_tot + k_tot + (step * heads + h) * dv;
                let kh = l2(&mixed[ks..ks + dk]);
                let vh = &mixed[vs..vs + dv];
                let bval = 1.0 / (1.0 + (-(beta_in[(row * r + step) * heads + h] as f64)).exp());
                let mut delta = vec![0.0f64; dv];
                for j in 0..dv {
                    let mut pred = 0.0;
                    for i in 0..dk {
                        pred += s_f64[sb_off + i * dv + j] * kh[i];
                    }
                    delta[j] = bval * (vh[j] - pred);
                }
                for i in 0..dk {
                    for j in 0..dv {
                        s_f64[sb_off + i * dv + j] += kh[i] * delta[j];
                    }
                }
            }
            let mut raw = vec![0.0f64; dv];
            for j in 0..dv {
                let mut acc = 0.0;
                for i in 0..dk {
                    acc += s_f64[sb_off + i * dv + j] * qh[i];
                }
                let idx = (row * heads + h) * dv + j;
                raw[j] = acc * scale * silu(gate_in[idx] as f64);
            }
            let nw = &norm_w[h * dv..(h + 1) * dv];
            let nw64: Vec<f64> = nw.iter().map(|&v| v as f64).collect();
            let normd = rms_norm_f64(&raw, &nw64, 1e-5);
            exp_out[(row * heads + h) * dv..(row * heads + h + 1) * dv].copy_from_slice(&normd);
        }
    }
    let err_s = rel_l2(&prefill_s, &s_f64);
    let err_o = rel_l2(&prefill_out, &exp_out);
    assert!(
        err_s <= 1e-5 && err_o <= 1e-5,
        "gdp oracle err_s={err_s} err_o={err_o}"
    );
    eprintln!("PASS nemochonk_level1_gdp_and_rollback (err_s={err_s:.3e}, err_o={err_o:.3e})");
    Ok(())
}

mod iq;

/// Routed experts with their inputs, for any split over the tiers.
struct Grouped {
    lat: usize,
    inter: usize,
    e_cnt: usize,
    top_m: usize,
    m_rows: usize,
    up_data: Vec<u8>,
    dn_data: Vec<u8>,
    x_vec: Vec<f32>,
    id_bytes: Vec<u8>,
    route_w: Vec<f32>,
}
impl Grouped {
    fn run(&self, g: &mut Gpu, vram_n: usize, map_n: usize) -> Result<Vec<f32>> {
        self.run_as(g, vram_n, map_n, [Encoding::MXFP4; 2], false)
    }

    fn run_as(
        &self,
        g: &mut Gpu,
        vram_n: usize,
        map_n: usize,
        formats: [Encoding; 2],
        verify: bool,
    ) -> Result<Vec<f32>> {
        let Self {
            lat,
            inter,
            e_cnt,
            top_m,
            m_rows,
            ref up_data,
            ref dn_data,
            ref x_vec,
            ref id_bytes,
            ref route_w,
        } = *self;
        let up_bytes = formats[0].bytes(&[lat as u64, inter as u64])? as usize;
        let dn_bytes = formats[1].bytes(&[inter as u64, lat as u64])? as usize;
        let mut up_host = vec![0u64; e_cnt];
        let mut dn_host = vec![0u64; e_cnt];
        let mut _owners = Vec::new();
        let v_up = if vram_n > 0 {
            Some(g.alloc(vram_n * up_bytes)?)
        } else {
            None
        };
        let v_dn = if vram_n > 0 {
            Some(g.alloc(vram_n * dn_bytes)?)
        } else {
            None
        };
        if let (Some(u), Some(d)) = (v_up, v_dn) {
            u.upload(&up_data[..vram_n * up_bytes])?;
            d.upload(&dn_data[..vram_n * dn_bytes])?;
            for i in 0..vram_n {
                up_host[i] = u64::from(u.part(i * up_bytes, up_bytes));
                dn_host[i] = u64::from(d.part(i * dn_bytes, dn_bytes));
            }
        }
        if map_n > 0 {
            let mut mu = HostWeights::new(map_n * up_bytes, true)?;
            let mut md = HostWeights::new(map_n * dn_bytes, true)?;
            mu.copy_from_slice(&up_data[vram_n * up_bytes..(vram_n + map_n) * up_bytes]);
            md.copy_from_slice(&dn_data[vram_n * dn_bytes..(vram_n + map_n) * dn_bytes]);
            let du = mu.device().unwrap();
            let dd = md.device().unwrap();
            for i in 0..map_n {
                up_host[vram_n + i] = u64::from(du.part(i * up_bytes, up_bytes));
                dn_host[vram_n + i] = u64::from(dd.part(i * dn_bytes, dn_bytes));
            }
            _owners.push(mu);
            _owners.push(md);
        }
        let page_n = e_cnt - vram_n - map_n;
        let table = moe_nc::ExpertTable {
            kernels: moe_nc::Kernels::new(formats[0], formats[1])?,
            cache: None,
            up_ptrs: g.alloc(e_cnt * 8)?,
            down_ptrs: g.alloc(e_cnt * 8)?,
            up_host,
            down_host: dn_host,
            vram: vram_n,
            mapped: map_n,
            pageable: page_n,
            up_bytes,
            down_bytes: dn_bytes,
        };
        table.sync_ptrs()?;
        let sx = g.alloc(x_vec.len() * 4)?;
        let sout = g.alloc(x_vec.len() * 4)?;
        sx.upload(x_vec)?;
        let work = moe_nc::Work {
            recorded: false,
            verify,
            mailbox: &std::cell::RefCell::new(crate::resident::gpu::RouteMailbox::new(
                m_rows * top_m,
            )?),
            ids: g.alloc(id_bytes.len())?,
            weights: g.alloc(route_w.len() * 4)?,
            x_q8: g.alloc(m_rows * (lat / 32 * 36).max(lat * 2))?,
            inter_q8: g.alloc(m_rows * top_m * (inter / 32 * 36).max(inter * 2))?,
            branches: g.alloc(m_rows * top_m * lat * 4)?,
            slots: g.alloc((e_cnt + m_rows * top_m / 256 + 1) * 24 + m_rows * top_m * 4)?,
        };
        work.ids.upload(id_bytes)?;
        work.weights.upload(route_w)?;
        let mut stage = if page_n > 0 {
            let d0 = g.alloc(up_bytes + dn_bytes)?;
            let d1 = g.alloc(up_bytes + dn_bytes)?;
            let t0 = crate::resident::gpu::Transfer::new(d0, up_bytes + dn_bytes, None)?;
            let t1 = crate::resident::gpu::Transfer::new(d1, up_bytes + dn_bytes, Some(&t0))?;
            Some([t0, t1])
        } else {
            None
        };
        let ex = moe_nc::Executor {
            mapped: &_owners,
            table: &table,
            pageable_up: &up_data[(vram_n + map_n) * up_bytes..],
            pageable_down: &dn_data[(vram_n + map_n) * dn_bytes..],
            lat,
            inter,
            top: top_m,
            clamp: 16.0,
        };
        let mut stats = moe_nc::TrafficStats::default();
        ex.prefill_grouped(g, sx, sout, m_rows, &work, stage.as_mut(), &mut stats)?;
        let mut res = vec![0f32; x_vec.len()];
        sout.read(&mut res)?;
        drop(stage);
        Ok(res)
    }
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn nemochonk_level1_dsa_and_moe_3tier() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let mut rng = 0xabcd_ef01_2345_6789u64;
    // 1. DSA indexer score + top_k (including ties and NaN rejection)
    let total_len = 2100usize;
    let top_k = 2048usize;
    let rows = 3usize;
    let first = total_len - rows;
    let idx_k: Vec<f32> = (0..total_len * 128).map(|_| lcg(&mut rng) * 0.2).collect();
    let iq: Vec<f32> = (0..rows * 4 * 128).map(|_| lcg(&mut rng) * 0.2).collect();
    let iw: Vec<f32> = (0..rows * 4).map(|_| lcg(&mut rng)).collect();
    let lk = g.alloc(first * 128 * 2)?;
    let pk = g.alloc(rows * 128 * 2)?;
    let sk = g.alloc(total_len * 128 * 4)?;
    let siq = g.alloc(iq.len() * 4)?;
    let siw = g.alloc(iw.len() * 4)?;
    let scores = g.alloc(rows * total_len * 4)?;
    let out_ids = g.alloc(rows * top_k * 4)?;
    let err_flag = g.alloc(4)?;
    sk.upload(&idx_k)?;
    siq.upload(&iq)?;
    siw.upload(&iw)?;
    err_flag.clear()?;
    sparse::IdxCache {
        live: lk,
        pending: pk,
    }
    .stage(&g, sk.floats(first * 128, rows * 128), rows)?;
    // Upload first keys into live via temp stage
    let live_tmp = sparse::IdxCache {
        live: lk,
        pending: lk,
    };
    live_tmp.stage(&g, sk.floats(0, first * 128), first)?;
    let cache = sparse::IdxCache {
        live: lk,
        pending: pk,
    };
    sparse::score(&g, siq, siw, cache, scores, first, 0, rows, total_len)?;
    sparse::topk(
        &g, scores, out_ids, err_flag, total_len, top_k, first, 0, rows, None,
    )?;
    let mut err_val = [0u32; 1];
    err_flag.read(&mut err_val)?;
    assert_eq!(err_val[0], 0);
    let mut got_ids = vec![0u32; rows * top_k];
    out_ids.read(&mut got_ids)?;
    let mut got_scores = vec![0f32; rows * total_len];
    scores.read(&mut got_scores)?;
    for row in 0..rows {
        let valid = first + row + 1;
        let mut pairs: Vec<(f32, usize)> = (0..valid)
            .map(|p| (got_scores[row * total_len + p], p))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut exp: Vec<u32> = pairs.iter().take(top_k).map(|x| x.1 as u32).collect();
        exp.sort_unstable();
        assert_eq!(
            &got_ids[row * top_k..(row + 1) * top_k],
            &exp[..],
            "dsa top_k mismatch row {row}"
        );
    }
    let mut reference = Vec::new();
    let mut actual = Vec::new();
    for row in 0..rows {
        for pos in 0..=first + row {
            let mut acc = 0f64;
            for head in 0..4 {
                let dot: f64 = (0..128)
                    .map(|d| {
                        let k = half::f16::from_f32(idx_k[pos * 128 + d]).to_f64();
                        k * iq[(row * 4 + head) * 128 + d] as f64
                    })
                    .sum();
                acc += dot.max(0.) * iw[row * 4 + head] as f64 / 512f64.sqrt();
            }
            reference.push(acc);
            actual.push(got_scores[row * total_len + pos]);
        }
    }
    let err = rel_l2(&actual, &reference);
    eprintln!("indexer score rel_l2={err:e}");
    assert!(err <= 5e-4);
    // Verify NaN rejection in top_k
    let mut bad_scores = got_scores.clone();
    bad_scores[10] = f32::NAN;
    scores.upload(&bad_scores)?;
    err_flag.clear()?;
    sparse::topk(
        &g, scores, out_ids, err_flag, total_len, top_k, first, 0, rows, None,
    )?;
    err_flag.read(&mut err_val)?;
    assert_eq!(err_val[0], 1, "NaN must set err_flag");

    // 2. Biased 512/10 router (NaN rejection + unbiased renorm * 3.16)
    let mut rg = Gpu::open_dense()?;
    let n_exp = 512usize;
    let top = 10usize;
    let logits: Vec<f32> = (0..n_exp).map(|_| lcg(&mut rng) * 2.0).collect();
    let bias: Vec<f32> = (0..n_exp).map(|_| lcg(&mut rng) * 0.5).collect();
    let (sl, sb, sids, sw) = (
        rg.alloc(n_exp * 4)?,
        rg.alloc(n_exp * 4)?,
        rg.alloc(top * 2)?,
        rg.alloc(top * 4)?,
    );
    sl.upload(&logits)?;
    sb.upload(&bias)?;
    let rc = moe_nc::RouteConfig {
        experts: n_exp,
        top,
        scale: 3.16,
        sigmoid: true,
        norm: true,
        bias_on_logits: false,
    };
    rc.route(&rg, sl, Some(sb), 1, sids, sw, None)?;
    let mut rid_b = vec![0u8; top * 2];
    let mut rw = vec![0f32; top];
    sids.read(&mut rid_b)?;
    sw.read(&mut rw)?;
    let rids: Vec<u16> = rid_b
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u16::from_le_bytes(*p))
        .collect();
    let mut scored: Vec<(f64, f64, u16)> = (0..n_exp)
        .map(|i| {
            let p = 1.0 / (1.0 + (-(logits[i] as f64)).exp());
            (p + bias[i] as f64, p, i as u16)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
    let exp_ids: Vec<u16> = scored.iter().take(top).map(|x| x.2).collect();
    assert_eq!(rids, exp_ids);
    let mass: f64 = scored.iter().take(top).map(|x| x.1).sum();
    let exp_w: Vec<f64> = scored.iter().take(top).map(|x| x.1 / mass * 3.16).collect();
    assert!(rel_l2(&rw, &exp_w) <= 1e-5);
    // Both local candidates can win, including equal scores across waves.
    // The first two IDs belong to the same lane.
    let mut ties = vec![f32::NEG_INFINITY; n_exp];
    for id in [0, 256, 257, 258, 320, 350, 401, 472, 487, 511] {
        ties[id] = 1.;
    }
    sl.upload(&ties)?;
    let record = rg.alloc(top * 4)?;
    rc.route(&rg, sl, None, 1, sids, sw, Some(record))?;
    let mut got = [0u32; 10];
    record.read(&mut got)?;
    assert_eq!(got, [0, 256, 257, 258, 320, 350, 401, 472, 487, 511]);
    let mut bad_l = logits.clone();
    bad_l[7] = f32::INFINITY;
    sl.upload(&bad_l)?;
    rc.route(&rg, sl, Some(sb), 1, sids, sw, None)?;
    sw.read(&mut rw)?;
    assert!(rw.iter().all(|v| v.is_nan()));

    // 3. 3-tier MXFP4 MoE parity: all-VRAM vs VRAM+Mapped+Pageable (1-row decode & 9-row grouped prefill)
    let (lat, inter) = (64usize, 64usize);
    let e_cnt = 12usize;
    let top_m = 4usize;
    let up_bytes = (lat / 32) * 17 * inter;
    let dn_bytes = (inter / 32) * 17 * lat;
    let mut up_data = vec![0u8; e_cnt * up_bytes];
    let mut dn_data = vec![0u8; e_cnt * dn_bytes];
    for (i, b) in up_data.iter_mut().enumerate() {
        *b = if i % 17 == 0 {
            125
        } else {
            ((i * 37 + 13) & 0xff) as u8
        };
    }
    for (i, b) in dn_data.iter_mut().enumerate() {
        *b = if i % 17 == 0 {
            125
        } else {
            ((i * 53 + 7) & 0xff) as u8
        };
    }
    let m_rows = 37usize;
    let x_vec: Vec<f32> = (0..m_rows * lat).map(|_| lcg(&mut rng)).collect();
    let mut route_ids = vec![0u16; m_rows * top_m];
    let mut route_w = vec![0f32; m_rows * top_m];
    for r in 0..m_rows {
        for j in 0..top_m {
            route_ids[r * top_m + j] = ((r * 3 + j * 2) % e_cnt) as u16;
            route_w[r * top_m + j] = 0.25;
        }
    }
    let id_bytes: Vec<u8> = route_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let grouped = Grouped {
        lat,
        inter,
        e_cnt,
        top_m,
        m_rows,
        up_data: up_data.clone(),
        dn_data: dn_data.clone(),
        x_vec: x_vec.clone(),
        id_bytes: id_bytes.clone(),
        route_w: route_w.clone(),
    };
    let run_split = |g: &mut Gpu, vram_n, map_n| grouped.run(g, vram_n, map_n);
    let all_vram = run_split(&mut g, e_cnt, 0)?;
    // Scalar FP32 reference with explicit Q8_1 rounding at both boundaries.
    let pack = |x: &[f32]| -> Vec<f32> {
        x.as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let d = block.iter().map(|v| v.abs()).fold(0f32, f32::max) / 127.;
                let rounded = half::f16::from_f32(d).to_f32();
                block.iter().map(move |v| {
                    if d == 0. {
                        0.
                    } else {
                        (v / d).round_ties_even() * rounded
                    }
                })
            })
            .collect()
    };
    let project = |data: &[u8], id: usize, x: &[f32]| -> Vec<f32> {
        data[id * up_bytes..][..up_bytes]
            .chunks_exact(lat / 32 * 17)
            .map(|row| {
                (0..lat)
                    .map(|i| {
                        let block = &row[i / 32 * 17..];
                        let code = (block[i % 16 + 1] >> (i % 32 / 16 * 4)) & 15;
                        let w = [0., 1., 2., 3., 4., 6., 8., 12.][(code & 7) as usize];
                        x[i] * if code < 8 { w } else { -w } * 2f32.powi(block[0] as i32 - 128)
                    })
                    .sum()
            })
            .collect()
    };
    let mut expected = vec![0f64; x_vec.len()];
    for (slot, &id) in route_ids.iter().enumerate() {
        let offset = slot / top_m * lat;
        let x = pack(&x_vec[offset..offset + lat]);
        let mut up = project(&up_data, id as usize, &x);
        for v in &mut up {
            *v = (16. * (v.max(0.) / 16.).tanh()).powi(2);
        }
        for (i, v) in project(&dn_data, id as usize, &pack(&up))
            .into_iter()
            .enumerate()
        {
            expected[offset + i] += (v * route_w[slot]) as f64;
        }
    }
    let err = rel_l2(&all_vram, &expected);
    eprintln!("grouped MXFP4 rel_l2={err:e}");
    assert!(err <= 5e-4);
    let vram_map = run_split(&mut g, 4, 8)?;
    let three_tier = run_split(&mut g, 4, 4)?;
    let ref64: Vec<f64> = all_vram.iter().map(|&v| v as f64).collect();
    assert!(
        rel_l2(&vram_map, &ref64) == 0.0,
        "VRAM+Mapped must match all-VRAM bit-for-bit"
    );
    assert!(
        rel_l2(&three_tier, &ref64) == 0.0,
        "VRAM+Mapped+Pageable must match all-VRAM bit-for-bit"
    );

    // 4. 1-row decode_one 3-tier parity with >= 3 pageable hits (exercises double-buffered ring rotation).
    let run_decode_split = |g: &mut Gpu,
                            vram_n: usize,
                            map_n: usize,
                            bad_weight: Option<f32>|
     -> Result<Vec<f32>> {
        let mut up_host = vec![0u64; e_cnt];
        let mut dn_host = vec![0u64; e_cnt];
        let mut _owners = Vec::new();
        let v_up = if vram_n > 0 {
            Some(g.alloc(vram_n * up_bytes)?)
        } else {
            None
        };
        let v_dn = if vram_n > 0 {
            Some(g.alloc(vram_n * dn_bytes)?)
        } else {
            None
        };
        if let (Some(u), Some(d)) = (v_up, v_dn) {
            u.upload(&up_data[..vram_n * up_bytes])?;
            d.upload(&dn_data[..vram_n * dn_bytes])?;
            for i in 0..vram_n {
                up_host[i] = u64::from(u.part(i * up_bytes, up_bytes));
                dn_host[i] = u64::from(d.part(i * dn_bytes, dn_bytes));
            }
        }
        if map_n > 0 {
            let mut mu = HostWeights::new(map_n * up_bytes, true)?;
            let mut md = HostWeights::new(map_n * dn_bytes, true)?;
            mu.copy_from_slice(&up_data[vram_n * up_bytes..(vram_n + map_n) * up_bytes]);
            md.copy_from_slice(&dn_data[vram_n * dn_bytes..(vram_n + map_n) * dn_bytes]);
            let du = mu.device().unwrap();
            let dd = md.device().unwrap();
            for i in 0..map_n {
                up_host[vram_n + i] = u64::from(du.part(i * up_bytes, up_bytes));
                dn_host[vram_n + i] = u64::from(dd.part(i * dn_bytes, dn_bytes));
            }
            _owners.push(mu);
            _owners.push(md);
        }
        let page_n = e_cnt - vram_n - map_n;
        let mut table = moe_nc::ExpertTable {
            kernels: moe_nc::Kernels::new(Encoding::MXFP4, Encoding::MXFP4)?,
            cache: moe_nc::Cache::new(&up_host, &dn_host, vram_n, if vram_n == 2 { 2 } else { 0 }),
            up_ptrs: g.alloc(e_cnt * 8)?,
            down_ptrs: g.alloc(e_cnt * 8)?,
            up_host,
            down_host: dn_host,
            vram: vram_n,
            mapped: map_n,
            pageable: page_n,
            up_bytes,
            down_bytes: dn_bytes,
        };
        table.sync_ptrs()?;
        let dec_ids: Vec<u16> = vec![0, 5, 9, 10]; // 3+ hits in pageable when vram=4, map=4
        let mut dec_w: Vec<f32> = vec![0.25; 4];
        if let Some(bad) = bad_weight {
            dec_w[1] = bad;
        }
        let id_b: Vec<u8> = dec_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sx = g.alloc(lat * 4)?;
        let sout = g.alloc(lat * 4)?;
        sx.upload(&x_vec[..lat])?;
        let sentinel = vec![123.0f32; lat];
        if bad_weight.is_some() {
            sout.upload(&sentinel)?;
        }
        let work = moe_nc::Work {
            recorded: false,
            verify: false,
            mailbox: &std::cell::RefCell::new(crate::resident::gpu::RouteMailbox::new(
                m_rows * top_m,
            )?),
            ids: g.alloc(id_b.len())?,
            weights: g.alloc(dec_w.len() * 4)?,
            x_q8: g.alloc((lat / 32) * 36)?,
            inter_q8: g.alloc(top_m * (inter / 32) * 36)?,
            branches: g.alloc(top_m * lat * 4)?,
            slots: g.alloc(top_m * 4)?,
        };
        work.ids.upload(&id_b)?;
        work.weights.upload(&dec_w)?;
        let mut stage = if page_n > 0 {
            let d0 = g.alloc(up_bytes + dn_bytes)?;
            let d1 = g.alloc(up_bytes + dn_bytes)?;
            let t0 = crate::resident::gpu::Transfer::new(d0, up_bytes + dn_bytes, None)?;
            let t1 = crate::resident::gpu::Transfer::new(d1, up_bytes + dn_bytes, Some(&t0))?;
            Some([t0, t1])
        } else {
            None
        };
        let mut page_up = up_data[(vram_n + map_n) * up_bytes..].to_vec();
        let mut page_dn = dn_data[(vram_n + map_n) * dn_bytes..].to_vec();
        if let Some(c) = &table.cache {
            page_up.extend_from_slice(&up_data[..2 * up_bytes]);
            page_dn.extend_from_slice(&dn_data[..2 * dn_bytes]);
            c.hit(3, 10);
            c.hit(9, 5);
            let rings = stage.as_mut().unwrap();
            assert_eq!(
                table.warm(None, None, &_owners, &page_up, &page_dn, rings)?,
                2
            );
            assert_eq!(
                table.warm(None, None, &_owners, &page_up, &page_dn, rings)?,
                0
            );
        }
        let ex = moe_nc::Executor {
            mapped: &_owners,
            table: &table,
            pageable_up: &page_up,
            pageable_down: &page_dn,
            lat,
            inter,
            top: top_m,
            clamp: 16.0,
        };
        let mut stats = moe_nc::TrafficStats::default();
        let call = ex.decode_one(g, sx, sout, &work, stage.as_mut(), &mut stats);
        let mut res = vec![0f32; lat];
        sout.read(&mut res)?;
        drop(stage);
        if bad_weight.is_some() {
            let err = call.expect_err("nonfinite decode_one weight must fail");
            assert!(err.to_string().contains("nonfinite"), "{err}");
            assert_eq!(res, sentinel, "a bad weight must leave the output alone");
        } else {
            call?;
            if (vram_n, map_n) == (4, 4) {
                assert_eq!(stats.staged_bytes, (up_bytes + dn_bytes) as u64);
                assert_eq!(
                    (stats.vram_hits, stats.mapped_hits, stats.pageable_hits),
                    (1, 1, 2)
                );
            }
        }
        Ok(res)
    };
    let dec_vram = run_decode_split(&mut g, e_cnt, 0, None)?;
    assert!(dec_vram.iter().all(|v| v.is_finite()) && dec_vram.iter().any(|&v| v != 0.));
    let staged = run_decode_split(&mut g, 4, 4, None)?;
    assert!(
        staged
            .iter()
            .map(|v| v.to_bits())
            .eq(dec_vram.iter().map(|v| v.to_bits()))
    );
    let dec_3tier = run_decode_split(&mut g, 2, 2, None)?;
    assert!(
        dec_3tier
            .iter()
            .map(|v| v.to_bits())
            .eq(dec_vram.iter().map(|v| v.to_bits())),
        "decode_one 3-tier (>=3 pageable) must match bit-for-bit"
    );
    // 4b. Non-finite router weight rejection in decode_one on BOTH pure-VRAM and 3-tier paths.
    for (vram_n, map_n) in [(e_cnt, 0), (2, 2)] {
        for bad in [f32::NAN, f32::INFINITY] {
            let _ = run_decode_split(&mut g, vram_n, map_n, Some(bad))?;
        }
    }

    // 5. Boundary check: sparse top_k when valid < top_k must match dense attention (no duplicate KV positions!).
    let b_first = 10usize;
    let b_rows = 4usize;
    let b_total = b_first + b_rows;
    let b_topk = 32usize;
    let kv_row = 256 / 32 * 68;
    let k_in: Vec<f32> = (0..b_total * 256).map(|_| lcg(&mut rng) * 0.3).collect();
    let v_in: Vec<f32> = (0..b_total * 256).map(|_| lcg(&mut rng) * 0.3).collect();
    let q_in: Vec<f32> = (0..b_rows * 16 * 256)
        .map(|_| lcg(&mut rng) * 0.3)
        .collect();
    let skf = g.alloc(b_total * 256 * 4)?;
    let svf = g.alloc(b_total * 256 * 4)?;
    let sqf = g.alloc(b_rows * 16 * 256 * 4)?;
    skf.upload(&k_in)?;
    svf.upload(&v_in)?;
    sqf.upload(&q_in)?;
    let kv_c = kv::Cache {
        live: g.alloc(b_total * kv_row)?,
        pending: g.alloc(b_rows * kv_row)?,
        window: 0,
        bytes: kv_row,
    };
    let live_stage = kv::Cache {
        pending: kv_c.live,
        ..kv_c
    };
    live_stage.stage(&g, skf, svf, b_first)?;
    kv_c.stage(
        &g,
        skf.floats(b_first * 256, b_rows * 256),
        svf.floats(b_first * 256, b_rows * 256),
        b_rows,
    )?;
    for (rows, n) in [(kv_c.live, b_first), (kv_c.pending, b_rows)] {
        let mut stored = vec![0u8; n * kv_row];
        rows.read(&mut stored)?;
        assert!(stored.chunks(kv_row).all(|r| r.iter().any(|&b| b != 0)));
    }
    let dummy_scores = g.alloc(b_rows * b_total * 4)?;
    dummy_scores.clear()?;
    let b_ids = g.alloc(b_rows * b_topk * 4)?;
    let b_err = g.alloc(4)?;
    b_err.clear()?;
    sparse::topk(
        &g,
        dummy_scores,
        b_ids,
        b_err,
        b_total,
        b_topk,
        b_first,
        0,
        b_rows,
        None,
    )?;
    let b_work = g.alloc(128 * 16 * 258 * 4)?;
    let o_dense = g.alloc(b_rows * 16 * 256 * 4)?;
    let o_sparse = g.alloc(b_rows * 16 * 256 * 4)?;
    for heads in [8, 16] {
        let geom = spud_format::TransformerLayer {
            heads,
            kv: 1,
            dim: 256,
            rotary: 0,
            base: 10000.0,
            scale: 1.0 / 16.0,
            frequencies: false,
            tied_kv: false,
        };
        attn::Attention {
            layer: geom,
            cap: 0.0,
            cache: kv_c,
            first: b_first,
            rows: b_rows,
        }
        .run(&g, sqf, None, b_work, o_dense)?;
        b_work.clear()?;
        sparse::attend(
            &g,
            sqf,
            kv_c,
            b_ids,
            b_work,
            o_sparse,
            b_first,
            b_topk,
            b_rows,
            heads,
            1,
            1.0 / 16.0,
            false,
        )?;
        let mut rd = vec![0f32; b_rows * heads * 256];
        let mut rs = vec![0f32; b_rows * heads * 256];
        o_dense.floats(0, rd.len()).read(&mut rd)?;
        o_sparse.floats(0, rs.len()).read(&mut rs)?;
        assert!(rd.iter().all(|v| v.is_finite()) && rd.iter().any(|&v| v != 0.));
        let rd64: Vec<f64> = rd.iter().map(|&v| v as f64).collect();
        let b_err_l2 = rel_l2(&rs, &rd64);
        assert!(
            b_err_l2 <= 1e-5,
            "sparse valid<top_k vs dense rel_l2={b_err_l2}"
        );
        eprintln!("PASS nemochonk_level1_dsa_and_moe_3tier (boundary rel_l2={b_err_l2:.3e})");
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn nemochonk_level1_chronological_ties() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let k = 2048;
    let ids = g.alloc(k * 4)?;
    let err = g.alloc(4)?;
    let state = g.alloc(pages::RADIX_STATE)?;
    // The distributed kernels stop at 65,536 tokens.
    for (n, state) in [
        (65539, None),
        (65535, None),
        (65535, Some(state)),
        (65536, Some(state)),
    ] {
        let scores = g.alloc(n * 4)?;
        for stride in [1, 37, 257, 4096] {
            let mut values: Vec<f32> = (0..n)
                .map(|i| match i {
                    _ if i % stride == 0 => 1.,
                    _ if i % 5 == 3 => f32::NEG_INFINITY,
                    _ if i % 2 == 0 => -0.,
                    _ => 0.,
                })
                .collect();
            scores.upload(&values)?;
            err.clear()?;
            ids.clear()?;
            if let Some(state) = state {
                state.upload(&[!0u32; pages::RADIX_STATE / 4])?;
            }
            sparse::topk(&g, scores, ids, err, n, k, n - 1, 0, 1, state)?;
            let mut got = vec![0u32; k];
            ids.read(&mut got)?;
            let rank = |i: u32| match values[i as usize] {
                1. => 0,
                f32::NEG_INFINITY => 2,
                _ => 1,
            };
            let mut want: Vec<u32> = (0..n as u32).collect();
            want.sort_by_key(|&i| (rank(i), i));
            want.truncate(k);
            want.sort_unstable();
            assert_eq!(got, want);
            let mut flag = [1u32];
            err.read(&mut flag)?;
            assert_eq!(flag, [0]);
            for bad in [f32::NAN, f32::INFINITY] {
                values[n - 1] = bad;
                scores.upload(&values)?;
                err.clear()?;
                if let Some(state) = state {
                    state.upload(&[!0u32; pages::RADIX_STATE / 4])?;
                }
                sparse::topk(&g, scores, ids, err, n, k, n - 1, 0, 1, state)?;
                err.read(&mut flag)?;
                assert_eq!(flag, [1]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive gfx1201 timing probe"]
fn nemochonk_radix_sweep() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let state = g.alloc(pages::RADIX_STATE)?;
    for n in [4096usize, 8192, 16384, 65536] {
        let k = 2048usize;
        let scores = g.alloc(n * 4)?;
        let ids = g.alloc(k * 4)?;
        let err = g.alloc(4)?;
        err.clear()?;
        let mut seed = 41167u64;
        let values: Vec<_> = (0..n).map(|_| lcg(&mut seed).max(0.)).collect();
        scores.upload(&values)?;
        let mut gold: Vec<u32> = (0..n as u32).collect();
        gold.sort_by(|&x, &y| {
            values[y as usize]
                .total_cmp(&values[x as usize])
                .then(x.cmp(&y))
        });
        gold.truncate(k);
        gold.sort_unstable();
        for state in [None, Some(state), Some(state), None, None, Some(state)] {
            ids.clear()?;
            err.clear()?;
            g.sync_compute()?;
            let start = std::time::Instant::now();
            for _ in 0..100 {
                sparse::topk(&g, scores, ids, err, n, k, n - 1, 0, 1, state)?;
            }
            g.sync_compute()?;
            eprintln!(
                "n={n} distributed={} us={}",
                state.is_some(),
                start.elapsed().as_secs_f64() * 1e4
            );
            let mut got = vec![0u32; k];
            ids.read(&mut got)?;
            assert_eq!(got, gold);
            let mut flag = [1u32];
            err.read(&mut flag)?;
            assert_eq!(flag, [0]);
        }
    }
    Ok(())
}

// The same experts through the matrix units, with the latent width of the
// released model and a quarter of its hidden width, against FP64. One expert
// takes more slots than a run holds.
#[test]
#[ignore = "requires gfx1201"]
fn grouped_mxfp4_on_the_matrix_units() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    // The longer tile has more slots than hidden rows.
    matrix_unit_experts(&mut g, 301)?;
    matrix_unit_experts(&mut g, 4301)
}

fn matrix_unit_experts(g: &mut Gpu, m_rows: usize) -> Result<()> {
    let (lat, inter, e_cnt, top_m) = (768usize, 1024usize, 24usize, 4usize);
    let mut rng = 0x1234_5678u32;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng >> 8
    };
    let mut blocks = |bytes: usize| -> Vec<u8> {
        (0..bytes)
            .map(|i| if i % 17 == 0 { 122 } else { next() as u8 })
            .collect()
    };
    let up_data = blocks(e_cnt * lat / 32 * 17 * inter);
    let dn_data = blocks(e_cnt * inter / 32 * 17 * lat);
    let x_vec: Vec<f32> = (0..m_rows * lat)
        .map(|_| next() as f32 / (1 << 23) as f32 - 1.)
        .collect();
    let route = |r: usize, j: usize| match j {
        0 => 5,
        _ => (6 + r * (j + 1) + j * 7) % e_cnt,
    };
    let ids: Vec<usize> = (0..m_rows * top_m)
        .map(|s| route(s / top_m, s % top_m))
        .collect();
    let route_w: Vec<f32> = (0..m_rows * top_m)
        .map(|s| 0.1 + (s % 7) as f32 * 0.1)
        .collect();
    let mut case = Grouped {
        lat,
        inter,
        e_cnt,
        top_m,
        m_rows,
        up_data,
        dn_data,
        x_vec,
        id_bytes: ids.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect(),
        route_w,
    };
    let project = |data: &[u8], id: usize, k: usize, n: usize, x: &[f64]| -> Vec<f64> {
        let stride = k / 32 * 17;
        data[id * stride * n..][..stride * n]
            .chunks_exact(stride)
            .map(|row| {
                (0..k)
                    .map(|i| {
                        let block = &row[i / 32 * 17..];
                        let code = (block[i % 16 + 1] >> (i % 32 / 16 * 4)) & 15;
                        let w = [0., 1., 2., 3., 4., 6., 8., 12.][(code & 7) as usize];
                        let w = if code < 8 { w } else { -w };
                        x[i] * w * 2f64.powi(i32::from(block[0]) - 128)
                    })
                    .sum()
            })
            .collect()
    };
    g.policy.prompt16 = true;
    let half = case.run(g, e_cnt, 0)?;
    let (mut got, mut want) = (vec![], vec![]);
    for r in (0..m_rows)
        .step_by(m_rows / 10)
        .chain([255, 256, m_rows - 1])
    {
        let x: Vec<f64> = case.x_vec[r * lat..][..lat]
            .iter()
            .map(|&v| v.into())
            .collect();
        let mut sum = vec![0f64; lat];
        for j in 0..top_m {
            let id = ids[r * top_m + j];
            let mut h = project(&case.up_data, id, lat, inter, &x);
            for v in &mut h {
                *v = (16. * (v.max(0.) / 16.).tanh()).powi(2);
            }
            let w = f64::from(case.route_w[r * top_m + j]);
            for (s, v) in sum
                .iter_mut()
                .zip(project(&case.dn_data, id, inter, lat, &h))
            {
                *s += w * v;
            }
        }
        got.extend_from_slice(&half[r * lat..][..lat]);
        want.extend(sum);
    }
    let error = rel_l2(&got, &want);
    eprintln!("matrix-unit MXFP4 experts, {m_rows} rows rel_l2={error:e}");
    assert!(error < 1e-3);
    // Where the weights are never changes a bit.
    for (vram, mapped) in [(8, 16), (8, 8), (0, 0)] {
        let split = case.run(g, vram, mapped)?;
        assert!(
            half.iter()
                .zip(&split)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    g.policy.prompt16 = false;
    let before = case.run(g, e_cnt, 0)?;
    let before: Vec<f64> = before.iter().map(|&v| v.into()).collect();
    assert!(rel_l2(&half, &before) < 2e-2);
    // The clamp would turn an infinite sum into a plausible number.
    g.policy.prompt16 = true;
    case.x_vec[77 * lat + 300] = f32::INFINITY;
    for (i, (a, b)) in half.iter().zip(case.run(g, e_cnt, 0)?).enumerate() {
        let fine = if i / lat == 77 {
            b.is_nan()
        } else {
            a.to_bits() == b.to_bits()
        };
        assert!(fine, "{i}: {a} and {b}");
    }
    Ok(())
}
