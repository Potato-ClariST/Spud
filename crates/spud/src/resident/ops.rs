//! Residual stream mixing, PLE injection and recurrent layer updates.
use super::*;
use operators::hc;
use spud_format::layout::Encoding;
use weights::quant::Hc;

impl Ops<'_> {
    pub(super) fn read(&self, sub: Hc) -> Result<Option<Span>> {
        self.read_with(sub, false)
    }

    /// Add this sublayer's `output` to the streams, as `inject` does, then
    /// read `sub`. Prompt tiles do both in the pass that packs the norm.
    pub(super) fn inject_read(&self, sub: Hc) -> Result<Option<Span>> {
        self.read_with(sub, true)
    }

    pub(super) fn read_tiled(&self, sub: Hc, inject: bool) -> Result<Option<Span>> {
        let n = self.n;
        // The up projection produces 32 KiB of transient gates per token.
        // Consume them in batches before the next batch overwrites scratch.
        // Keep the last batch large enough to use the same matrix kernels.
        if n >= 1024 {
            let mut base = 0;
            while base < n {
                let rows = if n - base < 896 { n - base } else { 768 };
                let part = Self {
                    streams: self.streams.floats(base * 8192, rows * 8192),
                    code: self.code.floats(base * 260, rows * 260),
                    input: self.input.floats(base * 2048, rows * 2048),
                    output: self.output.floats(base * 2048, rows * 2048),
                    n: rows,
                    ..*self
                };
                part.read_with(sub, inject)?;
                base += rows;
            }
            return Ok(None);
        }
        self.read_with(sub, inject)
    }

    fn read_with(&self, sub: Hc, inject: bool) -> Result<Option<Span>> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let norm = self.work.floats(0, n * 8192);
        let gates = self.work.floats(n * 8192, n * 8192);
        let decode = n == 1 || g.window.is_some();
        let write = sub != Hc::Output;
        let [gain, down, up] = sub.weights();
        let scaled = hc::Normed::Scaled {
            streams: self.streams,
            gain: l.get(gain),
            scales: norm,
        };
        // Routed experts always read packed rows, whatever the encodings of
        // the hyper-connection matrices.
        let finish = |x| -> Result<Option<Span>> {
            let packed = decode
                && ((g.policy.fused_decode && write) || (g.window.is_some() && sub == Hc::Ffn));
            let q = if packed {
                Some(g.quant.context("missing Q8_1 workspace")?)
            } else {
                None
            };
            hc::read(g, x, gates, self.input, q, n)?;
            Ok(q)
        };
        if decode
            && l.decode_hc(
                g,
                sub,
                (self.streams, inject.then_some(self.output)),
                norm.floats(0, n * 4),
                self.code,
                gates,
            )?
        {
            return finish(scaled);
        }
        if inject && decode {
            hc::inject(g, self.streams, self.code, self.output, n)?;
        }
        // The code still holds the previous sublayer's inject gates here.
        let fused = l.norm_mm(
            g,
            (self.streams, gain, norm),
            (inject && !decode).then_some((self.code, self.output)),
            down,
            self.code,
            n,
        )?;
        if fused
            && g.policy.prompt16
            && n >= 128
            && l.prompt_hc_read(g, sub, self.code, (self.streams, norm), self.input, n)?
        {
            return Ok(None);
        }
        if decode || !l.prompt_hc_up(g, sub, self.code, gates, n)? {
            weights::quant::hc_code(g, self.code, write, None, n)?;
            l.mm(g, up, self.code, gates, n)?;
        }
        finish(if fused {
            scaled
        } else {
            hc::Normed::Rows(norm)
        })
    }

    pub(super) fn ple(&self, ring: Span) -> Result<()> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let q = self.work.floats(0, n * 8192);
        let k = self.work.floats(n * 8192, n * 8192);
        let gated = self.work.floats(n * 16384, n * 8192);
        l.mm(g, "ple_key.weight", self.input, k, n)?;
        l.mm(g, "ple_value.weight", self.input, self.output, n)?;
        for (x, name, out) in [
            (self.streams, "ple_norm_query.weight", q),
            (k, "ple_norm_key.weight", k),
        ] {
            operators::norm::fp32(g, x, l.get(name), out, n * 4, [2048; 3])?;
        }
        launch!(
            g,
            c"ple_gate",
            n * 4,
            256,
            self.streams,
            q,
            k,
            self.output,
            gated
        );
        let gain = l.get("ple_norm_conv.weight");
        operators::norm::fp32(g, gated, gain, gated, n * 4, [2048; 3])?;
        let [conv, tile] = if l.encoding("ple_conv1d.weight") == Encoding::BF16 {
            [c"conv_bf16", c"conv_tile_ple_bf16"]
        } else {
            [c"conv", c"conv_tile_ple"]
        };
        // Prompt tiles outside speculative windows run every token in parallel.
        if g.window.is_none() && n >= 32 {
            let coeff = l.get("ple_conv1d.weight");
            launch!(
                g,
                tile,
                256,
                1024,
                gated,
                coeff,
                ring,
                self.pos,
                self.streams,
                n as u32
            );
            return Ok(());
        }
        let [one, two, three, four, five, six, seven, eight] = g.versions(ring)?;
        launch!(
            g,
            conv,
            32,
            256,
            gated,
            l.get("ple_conv1d.weight"),
            ring,
            self.pos,
            3u32,
            self.streams,
            n as u32,
            one,
            two,
            three,
            four,
            five,
            six,
            seven,
            eight
        );
        Ok(())
    }

    pub(super) fn delta(&self, index: usize, cache: &Cache, packed: Option<Span>) -> Result<()> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let qkv = self.work.floats(0, n * 12288);
        let ba = self.work.floats(n * 12288, n * 64);
        let y = self.work.floats(n * 12352, n * 4096);
        let ring = cache.conv.floats(index * 3 * 8192, 3 * 8192);
        let mem = cache.recurrence.part(index << 21, 1 << 21);
        l.project_input(g, "attn_qkv_gate.weight", self.input, qkv, n, packed)?;
        l.project_input(g, "ssm_beta_alpha.weight", self.input, ba, n, packed)?;
        if packed.is_some() && n == 1 {
            launch!(
                g,
                c"decode_conv_unit",
                64,
                128,
                qkv,
                l.get("ssm_conv1d.weight"),
                ring,
                self.pos
            );
        } else if g.window.is_some() {
            let [one, two, three, four, five, six, seven, eight] = g.versions(ring)?;
            launch!(
                g,
                c"window_conv_unit",
                64,
                128,
                qkv,
                l.get("ssm_conv1d.weight"),
                ring,
                self.pos,
                n as u32,
                one,
                two,
                three,
                four,
                five,
                six,
                seven,
                eight
            );
        } else if n >= 32 {
            let coeff = l.get("ssm_conv1d.weight");
            let kernel = c"conv_tile_unit";
            #[cfg(feature = "matrix-trial")]
            let kernel = g.prompt_kernel(kernel, n, &[qkv, ring]);
            launch!(g, kernel, 64, 1024, qkv, coeff, ring, self.pos, n as u32);
        } else {
            let [one, two, three, four, five, six, seven, eight] = g.versions(ring)?;
            launch!(
                g,
                c"conv",
                32,
                256,
                qkv,
                l.get("ssm_conv1d.weight"),
                ring,
                self.pos,
                1u32,
                self.streams,
                n as u32,
                one,
                two,
                three,
                four,
                five,
                six,
                seven,
                eight
            );
            grid!(g, c"unit_heads", 32, n, 128, qkv);
        }
        if g.policy.scan && n >= 16 {
            let gate = self.work.floats(n * 16448, n * 32);
            let beta = self.work.floats(n * 16480, n * 32);
            let chunks = n.div_ceil(16);
            let tp = self.work.floats(n * 16512, chunks * 32 * 256);
            launch!(
                g,
                c"scan_factors",
                n,
                32,
                ba,
                l.get("ssm_a"),
                l.get("ssm_dt.bias"),
                gate,
                beta
            );
            grid!(
                g,
                c"gdn_w12_prep_kernel",
                16,
                chunks,
                64,
                qkv,
                gate,
                beta,
                tp,
                crate::resident::gpu::Argument::U64(n as u64)
            );
            let packed_projection = l.output_projection16(g, "ssm_out.weight", n);
            let kernel = if packed_projection.is_some() {
                c"gdn_w12_scan_packed"
            } else {
                c"gdn_w12_scan_kernel"
            };
            #[cfg(feature = "matrix-trial")]
            let kernel = g.prompt_kernel(kernel, n, &[mem, qkv, gate, beta, tp, y]);
            launch!(
                g,
                kernel,
                32,
                256,
                mem,
                qkv,
                gate,
                beta,
                qkv.floats(8192, 4096),
                l.get("ssm_norm.weight"),
                tp,
                y,
                crate::resident::gpu::Argument::U64(n as u64)
            );
            if let Some(projection) = packed_projection {
                return projection.product16(g, y, self.output, n);
            }
        } else {
            let [one, two, three, four, five, six, seven, eight] = g.versions(mem)?;
            launch!(
                g,
                c"delta",
                1024,
                128,
                mem,
                qkv,
                ba,
                l.get("ssm_a"),
                l.get("ssm_dt.bias"),
                y,
                n as u32,
                one,
                two,
                three,
                four,
                five,
                six,
                seven,
                eight
            );
            if packed.is_some()
                && l.decode_delta_output(g, y, qkv.floats(8192, n * 12288 - 8192), self.output)?
            {
                return Ok(());
            }
            grid!(
                g,
                c"delta_gate",
                32,
                n,
                128,
                y,
                qkv.floats(8192, 4096),
                l.get("ssm_norm.weight")
            );
        }
        l.mm(g, "ssm_out.weight", y, self.output, n)
    }
}
