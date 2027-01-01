use super::*;
impl Layer {
    pub fn prompt_routes(
        &self,
        gpu: &Gpu,
        routes: &[u32],
        x: Span,
        work: Span,
        out: Span,
    ) -> Result<()> {
        let n = routes.len();
        if n == 0 {
            return Ok(());
        }
        let table = work.floats(0, n);
        let gate = work.floats(n, n * 512);
        let up = work.floats(n + n * 512, n * 512);
        let project = |name: &str, input: Span, output: Span| -> Result<()> {
            let m = &self.device[name];
            let down = m.cols == 512;
            let kernel = if down { c"prompt_q4" } else { c"prompt_iq4" };
            ensure!(output.size() >= n * m.rows * 4);
            ensure!(
                !matches!(m.blocks, Some(BlockKernel::ExpertQuant)),
                "{:?} experts need the Q8_1 workspace",
                m.enc
            );
            for (p, &pair) in routes.iter().enumerate() {
                let id = (pair & 255) as usize;
                let token = if down { p } else { (pair >> 8) as usize };
                ensure!(
                    id < m.data.size() / m.stride && (token + 1) * m.cols * 4 <= input.size(),
                    "invalid prompt route"
                );
                if m.blocks.is_none() {
                    m.project(
                        gpu,
                        input.floats(token * m.cols, m.cols),
                        output.floats(p * m.rows, m.rows),
                        id,
                    )?;
                }
            }
            if m.blocks.is_some() {
                gpu.grid(
                    kernel,
                    &m.label,
                    [m.rows / 4, n],
                    128,
                    &mut [m.data.into(), input.into(), output.into(), table.into()],
                )?;
            }
            Ok(())
        };
        gpu.upload("routes.h2d", table, routes)?;
        project("ffn_gate_exps.weight", x, gate)?;
        project("ffn_up_exps.weight", x, up)?;
        gpu.launch(c"swiglu", n * 2, 256, &mut [gate.into(), up.into()])?;
        project("ffn_down_exps.weight", gate, out)
    }

    pub fn routed(&self, gpu: &Gpu, ids: &[usize], x: Span, work: Span, out: Span) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let gate = work.floats(0, 8 * 512);
        let up = work.floats(8 * 512, 8 * 512);
        self.device["ffn_gate_exps.weight"].routed(gpu, x, gate, ids)?;
        self.device["ffn_up_exps.weight"].routed(gpu, x, up, ids)?;
        gpu.launch(c"swiglu", ids.len() * 2, 256, &mut [gate.into(), up.into()])?;
        self.device["ffn_down_exps.weight"].routed(gpu, gate, out, ids)
    }
}
