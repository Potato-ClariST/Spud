//! Dispatch target experts for short decode windows.
use super::*;

/// `first` of a routed grid whose slots have an address table, as in
/// experts.hpp.
const EXPERT_TABLE: u32 = u32::MAX;

/// The activation blocks of `n` experts, whose gate and up rows alternate.
fn glu_rows(g: &Gpu, gu: Span, n: usize, q: Span) -> Result<()> {
    let up = gu.floats(512, gu.size() / 4 - 512);
    linear::glu(g, gu, up, [1024, 512], n, 0, linear::Glu::Fp32, q)
}

// Use the same single-wave ggml arithmetic as quant_dense and experts.
// The separate Q8_1 scratch fits all nine pairs, including the shared one.
pub fn decode_experts(
    g: &Gpu,
    [sg, su, sd]: [Span; 3],
    [rg, ru, rd]: [Span; 3],
    routes: &[u32],
    input: (Span, Option<Span>),
    shared: Span,
    out: Span,
) -> Result<()> {
    let n = routes.len();
    let (x, packed) = input;
    let count = rg.size() / (4096 * 136);
    ensure!(ru.size() == count * 4096 * 136 && rd.size() == count * 4096 * 144);
    ensure!(n <= 8 && routes.iter().all(|&id| (id as usize) < count));
    ensure!(x.size() >= 2048 * 4 && shared.size() >= 2048 * 4 && out.size() >= n * 2048 * 4);
    let mut ids = [0u8; 8];
    for (dst, &id) in ids.iter_mut().zip(routes) {
        *dst = u8::try_from(id)?;
    }
    let ids = u64::from_le_bytes(ids);
    let q = match packed {
        Some(q) => q,
        None => pack(g, x, 2048, 2048, 1, 0, None)?,
    };
    // First 8192 bytes hold either the common input (64 blocks) or the
    // nine hidden rows (144 blocks). Each Q8_1 block is 36 bytes.
    let gu = q.part(8192, (n + 1) * 1024 * 4);
    g.grid(
        c"decode_gu",
        "decode_gu",
        [128, (n + 1) * 2],
        128,
        &mut [
            sg.into(),
            su.into(),
            rg.into(),
            ru.into(),
            q.into(),
            gu.into(),
            crate::resident::gpu::Argument::U64(ids),
        ],
    )?;
    glu_rows(g, gu, n + 1, q)?;
    g.grid(
        c"decode_down",
        "decode_down",
        [512, n + 1],
        128,
        &mut [
            sd.into(),
            rd.into(),
            q.into(),
            shared.into(),
            out.into(),
            crate::resident::gpu::Argument::U64(ids),
        ],
    )
}

// Per-layer views of the two slabs. All slots, including those filled
// by post-prompt promotion, keep their original native block strides.
#[derive(Clone, Copy)]
pub struct DeviceExperts {
    pub layout: ExpertLayout,
    pub shared: [Span; 3],
    pub shared_types: [Encoding; 3],
    pub vram: [Span; 3],
    pub mapped: [Span; 3],
    pub first: usize,
    pub slots: Span,
    // When present, each table has 256 native matrix addresses. The
    // virtual VRAM prefix then includes host-backed temporary copies.
    pub tables: Option<[Span; 3]>,
    // Per-layer entries, valid only while this immutable routing map is live.
    pub window_cache: Option<Span>,
}

impl DeviceExperts {
    pub fn select(
        placement: Option<Self>,
        g: &Gpu,
        scores: Span,
        routes: Span,
        status: Span,
    ) -> Result<()> {
        let n = routes.size() / 64;
        ensure!(
            (1..=8).contains(&n)
                && scores.size() >= n * 256 * 4
                && placement.is_none_or(|p| p.slots.size() == 256)
                && (status.size() == 4 * n || status.size() == 12 * n)
        );
        g.launch(
            c"decode_top8",
            n,
            32,
            &mut [
                scores.into(),
                crate::resident::gpu::Argument::Buffer(placement.map_or(0, |p| p.slots.into())),
                (placement.map_or(256, |p| p.first as u32)).into(),
                routes.floats(0, 8).into(),
                routes.floats(8, 8).into(),
                status.into(),
                (if g.window.is_some()
                    && g.diagnostics.verify_costs.is_some()
                    && status.size() == 12 * n
                {
                    2
                } else {
                    u32::from(status.size() == 12 * n)
                })
                .into(),
            ],
        )
    }

    pub fn cache_kernels(&self, _gpu: &Gpu) -> Option<[&'static CStr; 2]> {
        if !self.layout.paired() {
            return None;
        }
        let gu = match self.layout.gate {
            #[cfg(feature = "matrix-trial")]
            Q5_K if _gpu.policy.matrix.verify.q5 => c"verify_gu_q5",
            #[cfg(feature = "matrix-trial")]
            Q6_K if _gpu.policy.matrix.verify.q6 => c"verify_gu_q6",
            IQ4_XS => c"window_gu_cache_iq4",
            Q4_K => c"window_gu_cache_q4",
            Q5_K => c"window_gu_cache_q5",
            #[cfg(feature = "matrix-trial")]
            enc if _gpu.policy.matrix.window_formats => super::kernels::cache_extension(enc, true)?,
            _ => return None,
        };
        let down = match self.layout.down {
            #[cfg(feature = "matrix-trial")]
            Q5_K if _gpu.policy.matrix.verify.q5 => c"verify_down_q5",
            #[cfg(feature = "matrix-trial")]
            Q6_K if _gpu.policy.matrix.verify.q6 => c"verify_down_q6",
            Q4_K => c"window_down_cache_q4",
            Q5_K => c"window_down_cache_q5",
            Q6_K => c"window_down_cache_q6",
            #[cfg(feature = "matrix-trial")]
            enc if _gpu.policy.matrix.window_formats => {
                super::kernels::cache_extension(enc, false)?
            }
            _ => return None,
        };
        Some([gu, down])
    }

    #[cfg(test)]
    pub fn run(&self, g: &Gpu, routes: Span, q: Span, out: Span) -> Result<()> {
        self.run_tracked(g, routes, q, out, None)
    }

    pub fn run_tracked(
        &self,
        g: &Gpu,
        routes: Span,
        q: Span,
        out: Span,
        status: Option<Span>,
    ) -> Result<()> {
        let n = routes.size() / 64;
        // The combined kernels handle Q8_0 shared matrices. Dispatch any
        // other encoding separately into its reserved slot for each token.
        let [sg, su, sd] = std::array::from_fn(|i| {
            if self.shared_types[i] == Q8_0 {
                u64::from(self.shared[i])
            } else {
                0
            }
        });
        let shared_dot = |i: usize,
                          k: usize,
                          r: usize,
                          src_stride: usize,
                          dst: Span,
                          dst_stride: usize|
         -> Result<()> {
            let enc = self.shared_types[i];
            if enc == Q8_0 {
                return Ok(());
            }
            for t in 0..n {
                g.launch(
                    vector_kernel(enc)?,
                    r / 4,
                    128,
                    &mut [
                        self.shared[i].into(),
                        q.part(t * src_stride, k / 32 * 36).into(),
                        dst.floats(t * dst_stride, r).into(),
                        u32::try_from(k)?.into(),
                        u32::try_from(r)?.into(),
                        crate::resident::gpu::Argument::U64(0),
                        0u32.into(),
                    ],
                )?;
            }
            Ok(())
        };
        let gates = Grids::gate_up(self.layout.gate, self.layout.up)?;
        let downs = Grids::down(self.layout.down)?;
        // One address per slot replaces the VRAM prefix when the slots span
        // several allocations.
        let [rg, ru, rd] = self.tables.unwrap_or(self.vram);
        let [hg, hu, hd] = self.mapped;
        let first = u32::try_from(self.first)?;
        let near = if self.tables.is_some() {
            EXPERT_TABLE
        } else {
            first
        };
        let label = |routed, loan| if self.tables.is_some() { loan } else { routed };
        let grouped = n > 1 && self.tables.is_some();
        // A single routed token has eight distinct ranks, so the same
        // wave can populate the read-through slots without a second copy.
        #[cfg(feature = "matrix-trial")]
        let grouped = grouped
            || (n == 1
                && g.policy.matrix.read_ways != 0
                && self.tables.is_some()
                && self.window_cache.is_some()
                && status.is_some_and(|s| s.size() == 12)
                && !g.capturing());
        // A single wave arbitrates this cache. Wider multi-tile windows
        // use the regular kernels without touching tags or cached bytes.
        let cache = self.window_cache.zip(status).filter(|(_, status)| {
            grouped && n <= 4 && status.size() == n * 12 && !g.window_cache_invalid.get()
        });
        let mut writes = None;
        let ids = if grouped {
            // The packed hidden vectors occupy 5,184 bytes per 8 KiB slot.
            // Each group needs 32 descriptor bytes and optionally 24 store bytes.
            let [gate, up, down] = self.tables.unwrap();
            let bytes = 9 * n * 32;
            let table = q.part(n * 8192 - bytes, bytes);
            let mut args = [crate::resident::gpu::Argument::U32(0); 16];
            args[..9].copy_from_slice(&[
                routes.into(),
                table.into(),
                u32::try_from(n)?.into(),
                gate.into(),
                up.into(),
                down.into(),
                crate::resident::gpu::Argument::Buffer(sg),
                crate::resident::gpu::Argument::Buffer(su),
                crate::resident::gpu::Argument::Buffer(sd),
            ]);
            if let Some((entries, status)) = cache {
                let stores = n * 9 * 24;
                let dst = q.part(n * 8192 - bytes - stores, stores);
                let [gb, ub, _] = self.layout.strides();
                let ways = entries.size() / 16;
                let limit = if cfg!(feature = "matrix-trial") {
                    64
                } else {
                    32
                };
                ensure!(entries.size().is_multiple_of(16) && (1..=limit).contains(&ways));
                args[9..].copy_from_slice(&[
                    dst.into(),
                    entries.into(),
                    u32::try_from(entries.size() / 16)?.into(),
                    first.into(),
                    u32::try_from(gb)?.into(),
                    u32::try_from(ub)?.into(),
                    status.into(),
                ]);
                let kernels = self
                    .cache_kernels(g)
                    .context("unsupported window cache format")?;
                let planner = c"window_groups_cache";
                #[cfg(feature = "matrix-trial")]
                let planner = if ((n == 1 || ways > 32)
                    && g.policy.matrix.read_ways != 0
                    && g.policy.matrix.recent)
                    || g.policy.matrix.verify.lru
                {
                    if ways > 32 {
                        c"window_groups_recent64"
                    } else {
                        c"window_groups_recent"
                    }
                } else {
                    ensure!(ways <= 32, "two banks require recency");
                    planner
                };
                // Tags precede their data on one stream. A rejected submission
                // must leave every subsequent call on the uncached path.
                g.window_cache_invalid.set(true);
                g.launch(planner, 1, 32, &mut args)?;
                writes = Some((dst, kernels));
            } else {
                g.launch(
                    c"window_groups",
                    n.div_ceil(crate::resident::VERIFY_TILE),
                    32,
                    &mut args[..9],
                )?;
            }
            table
        } else {
            routes.floats(0, 8)
        };
        let gu = q.part(n * 8192, n * 9 * 1024 * 4);
        ensure!((1..=8).contains(&n) && out.size() >= n * 9 * 2048 * 4);
        shared_dot(0, 2048, 512, 64 * 36, gu, 9 * 1024)?;
        shared_dot(
            1,
            2048,
            512,
            64 * 36,
            gu.floats(512, n * 9 * 1024 - 512),
            9 * 1024,
        )?;
        if let Some((dst, [kernel, _])) = writes {
            g.grid(
                kernel,
                "loan_gu",
                [18 * n, 128],
                128,
                &mut [ids.into(), q.into(), gu.into(), dst.into()],
            )?;
        } else {
            for grid in gates.into_iter().flatten() {
                if grouped {
                    g.grid(
                        grid.window,
                        "loan_gu",
                        [18 * n, 128],
                        128,
                        &mut [ids.into(), q.into(), gu.into(), grid.only.into()],
                    )?;
                } else {
                    g.grid(
                        grid.routed,
                        label("routed_gu", "loan_gu"),
                        [18 * n, 128],
                        128,
                        &mut [
                            crate::resident::gpu::Argument::Buffer(sg),
                            crate::resident::gpu::Argument::Buffer(su),
                            rg.into(),
                            ru.into(),
                            hg.into(),
                            hu.into(),
                            near.into(),
                            ids.into(),
                            q.into(),
                            gu.into(),
                            grid.only.into(),
                        ],
                    )?;
                }
            }
        }
        glu_rows(g, gu, 9 * n, q)?;
        shared_dot(2, 512, 2048, 9 * 16 * 36, out, 9 * 2048)?;
        if let Some((dst, [_, kernel])) = writes {
            g.grid(
                kernel,
                "loan_down",
                [9 * n, 512],
                128,
                &mut [ids.into(), q.into(), out.into(), dst.into()],
            )?;
            g.window_cache_invalid.set(false);
            return Ok(());
        }
        if grouped {
            return g.grid(
                downs.window,
                "loan_down",
                [9 * n, 512],
                128,
                &mut [ids.into(), q.into(), out.into()],
            );
        }
        g.grid(
            downs.routed,
            label("routed_down", "loan_down"),
            [9 * n, 512],
            128,
            &mut [
                crate::resident::gpu::Argument::Buffer(sd),
                rd.into(),
                hd.into(),
                near.into(),
                ids.into(),
                q.into(),
                out.into(),
            ],
        )
    }
}
