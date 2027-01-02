use super::*;

/// Vector layout only. Each wave emits a complete set of channels.
/// Keep small matrices on the general grid to preserve parallelism.
#[cfg(feature = "matrix-trial")]
fn verify_kernel(enc: Encoding, k: usize, n: usize, rows: usize) -> Option<(&'static CStr, usize)> {
    if !(2..=9).contains(&rows) || !n.is_multiple_of(4) || !k.is_multiple_of(256) {
        return None;
    }
    macro_rules! panel {
        ($name:literal) => {
            [
                symbol!("sp_", $name, "_verify_2"),
                symbol!("sp_", $name, "_verify_3"),
                symbol!("sp_", $name, "_verify_4"),
                symbol!("sp_", $name, "_verify_5"),
                symbol!("sp_", $name, "_verify_6"),
                symbol!("sp_", $name, "_verify_7"),
                symbol!("sp_", $name, "_verify_8"),
                symbol!("sp_", $name, "_verify_9"),
            ][rows - 2]
        };
    }
    Some(match (enc, k) {
        (IQ3_XXS, _) => (panel!("iq3"), if rows <= 5 { 2 } else { 4 }),
        (Q5_K, 6656) if n >= 4096 => (panel!("q5k"), 4),
        (IQ3_S, 6656) if n >= 4096 => (panel!("iq3s"), 4),
        (IQ2_XS, 4096) if n >= 4096 => (panel!("iq2xs"), 4),
        _ => return None,
    })
}

/// The product of `rows` layout 0 rows with a whole matrix of `k` columns and
/// `n` outputs, for every model. Each result has the bits of a single row.
pub fn vectors(
    g: &Gpu,
    label: &str,
    (enc, data): (Encoding, Span),
    [k, n]: [usize; 2],
    q: Span,
    y: Span,
    rows: usize,
) -> Result<()> {
    ensure!(enc.bytes(&[k as u64, n as u64])? <= data.size() as u64);
    ensure!(
        rows > 0
            && k.is_multiple_of(32)
            && rows <= y.size() / 4 / n
            && rows <= q.size() / 36 / (k / 32)
    );
    #[cfg(feature = "matrix-trial")]
    if g.verifying
        && let Some((symbol, channels)) = verify_kernel(enc, k, n, rows)
    {
        return g.grid(
            symbol,
            label,
            [n.div_ceil(4 * channels), 1],
            128,
            &mut [
                data.into(),
                q.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(n)?.into(),
            ],
        );
    }
    if enc == Q8_K && rows >= 8 && g.window.is_none() {
        return g.grid(
            c"op_q8k_tile",
            label,
            [n, rows.div_ceil(8)],
            32,
            &mut [
                data.into(),
                q.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(n)?.into(),
                u32::try_from(rows)?.into(),
            ],
        );
    }
    // Keep short windows on the ordered vector path. Long native prompts use a
    // 64-row descriptor with a final partial group when necessary.
    if rows > 8 && g.window.is_none() && native_low_bits(enc) {
        return g.grid(
            tile_kernel(enc, true)?,
            label,
            [n.div_ceil(4), rows.div_ceil(64)],
            128,
            &mut [
                data.into(),
                q.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(n)?.into(),
                u32::try_from(rows)?.into(),
                0u32.into(),
                crate::resident::gpu::Argument::Buffer(0),
            ],
        );
    }
    #[cfg(feature = "matrix-trial")]
    if rows == 1
        && crate::resident::weights::quant::try_row(g, label, (enc, data), None, [k, n], q, y)?
    {
        return Ok(());
    }
    #[cfg(feature = "matrix-trial")]
    if wave_enabled(g)
        && (u64::from(q) | u64::from(y)).is_multiple_of(4)
        && let Some(name) = wave(enc, k, n, rows)
    {
        g.grid(
            name,
            label,
            [n.div_ceil(4), rows.div_ceil(4)],
            128,
            &mut [
                data.into(),
                crate::resident::gpu::Argument::Buffer(0),
                q.into(),
                y.into(),
                (k as u32).into(),
                (n as u32).into(),
            ],
        )?;
        return Ok(());
    }
    let one = rows == 1;
    #[cfg(feature = "matrix-trial")]
    if one
        && crate::ops::decode::project(
            g,
            crate::ops::Matrix { enc, data, k, n },
            None,
            q,
            y,
            Some(label),
        )?
    {
        return Ok(());
    }
    let mut args = [
        data.into(),
        q.into(),
        y.into(),
        u32::try_from(k)?.into(),
        u32::try_from(n)?.into(),
        if one {
            crate::resident::gpu::Argument::U64(0)
        } else {
            u32::try_from(rows)?.into()
        },
        0u32.into(),
    ];
    g.grid(
        if one {
            vector_kernel(enc)?
        } else {
            window_kernel(enc)?
        },
        label,
        [n.div_ceil(4), rows.div_ceil(4)],
        128,
        &mut args[..if one { 7 } else { 6 }],
    )
}
