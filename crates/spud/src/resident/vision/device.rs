//! No device allocations. The image encoder has exclusive access to the
//! recalled prefill span, on the same ordered stream as the decoder.
use super::*;
use spud_format::Tensor;

const FF: usize = 4304;
const MERGED: usize = 4 * D;

pub(super) fn required(pack: &dyn spud_reference::WeightSource, rows: usize) -> usize {
    // The patch kernel and positional table are uploaded as FP32. The
    // largest encoded projection (mm.0) already exceeds both sizes.
    let weights = pack
        .inventory()
        .tensors
        .iter()
        .filter(|t| t.role == Role::Vision)
        .map(|t| t.stored_bytes as usize)
        .max()
        .unwrap_or(0);
    (rows * (D + D + FF) + MERGED) * 4 + weights.max(2304 * D * 4)
}

pub(super) struct Uploads {
    file: Box<dyn spud_reference::WeightReader>,
    staging: super::super::gpu::WeightUploads,
}
impl Uploads {
    pub(super) fn new(pack: &dyn spud_reference::WeightSource) -> Result<Self> {
        Ok(Self {
            file: pack.reader()?,
            staging: super::super::gpu::WeightUploads::new()?,
        })
    }
}

struct Encoder<'a> {
    gpu: &'a Gpu,
    pack: &'a dyn spud_reference::WeightSource,
    uploads: &'a mut Uploads,
    weights: Span,
    bias: Span,
    rows: usize,
}

impl Encoder<'_> {
    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.pack
            .inventory()
            .tensors
            .iter()
            .find(|t| t.role == Role::Vision && t.name == name)
            .with_context(|| format!("missing vision tensor {name}"))
    }

    // Keep matrices in their native on-disk representation over PCIe.
    fn linear(
        &mut self,
        name: &str,
        x: Span,
        y: Span,
        rows: usize,
        residual: bool,
        gelu: bool,
    ) -> Result<()> {
        let t = self.tensor(&format!("{name}.weight"))?;
        let [k, m] = t.dims.as_slice() else {
            bail!("invalid projection shape")
        };
        let (k, m) = (*k as usize, *m as usize);
        let (offset, bytes, bf16) = (
            t.offset,
            t.stored_bytes as usize,
            t.encoding == Encoding::BF16,
        );
        ensure!(
            t.layout == Layout::DenseLe
                && matches!(t.encoding, Encoding::F32 | Encoding::BF16)
                && bytes == m * k * if bf16 { 2 } else { 4 }
                && k % 16 == 0
                && rows * k * 4 <= x.size()
                && rows * m * 4 <= y.size(),
            "invalid vision projection {name}"
        );
        let bias = read(self.pack, &format!("{name}.bias"))?;
        ensure!(bias.len() == m);
        self.bias.upload(&bias)?;
        self.uploads.file.seek(SeekFrom::Start(offset))?;
        // Finish each projection on the same ordered stream before reusing
        // its scratch. Two pinned slots overlap disk reads with DMA.
        self.uploads.staging.append(
            &mut self.uploads.file,
            self.weights.part(0, bytes),
            0,
            bytes,
        )?;
        grid!(
            self.gpu,
            c"vision_linear",
            m.div_ceil(64),
            rows.div_ceil(64),
            256,
            x,
            self.weights,
            self.bias,
            y,
            rows as u32,
            k as u32,
            m as u32,
            u32::from(bf16),
            u32::from(residual),
            u32::from(gelu)
        );
        Ok(())
    }

    fn norm(&self, name: &str, x: Span, y: Span) -> Result<()> {
        self.weights
            .upload(&read(self.pack, &format!("{name}.weight"))?)?;
        self.bias
            .upload(&read(self.pack, &format!("{name}.bias"))?)?;
        launch!(
            self.gpu,
            c"vision_norm",
            self.rows,
            256,
            x,
            self.weights,
            self.bias,
            y
        );
        Ok(())
    }
}

pub(super) fn encode(
    gpu: &Gpu,
    scratch: Span,
    pack: &dyn spud_reference::WeightSource,
    uploads: &mut Uploads,
    image: &mut Image,
    mut poll: impl FnMut() -> Result<()>,
    mut trace: Option<&mut Trace<'_>>,
) -> Result<()> {
    let n = image.w * image.h * 4;
    ensure!(
        n <= 4 * QWEN_NATIVE && n > 0 && scratch.size() >= required(pack, n),
        "insufficient vision workspace"
    );
    let x = scratch.floats(0, n * D);
    let a = scratch.floats(n * D, n * D);
    let b = scratch.floats(2 * n * D, n * FF);
    let offset = n * (2 * D + FF);
    let bias = scratch.floats(offset, MERGED);
    let start = (offset + MERGED) * 4;
    let weights = scratch.part(start, scratch.size() - start);
    let mut op = Encoder {
        gpu,
        pack,
        uploads,
        weights,
        bias,
        rows: n,
    };
    let mut check = |name: &str| -> Result<()> {
        if let Some(callback) = trace.as_mut() {
            let mut values = vec![0f32; n * D];
            x.read(&mut values)?;
            callback(name, &values)?;
        }
        Ok(())
    };
    poll()?;
    a.upload(&image.pixels())?;
    weights.upload(&patch_weights(pack)?)?;
    bias.upload(&read(pack, "v.patch_embd.bias")?)?;
    grid!(
        gpu,
        c"vision_linear",
        D / 64,
        n.div_ceil(64),
        256,
        a,
        weights,
        bias,
        x,
        n as u32,
        768u32,
        D as u32,
        0u32,
        0u32,
        0u32
    );
    weights.upload(&read(pack, "v.position_embd.weight")?)?;
    launch!(
        gpu,
        c"vision_position",
        n * (D / 128),
        128,
        x,
        weights,
        image.w as u32,
        image.h as u32
    );
    check("inp_pos_emb")?;
    for layer in 0..27 {
        poll()?;
        let name = |op: &str| format!("v.blk.{layer}.{op}");
        op.norm(&name("ln1"), x, a)?;
        op.linear(&name("attn_qkv"), a, b, n, false, false)?;
        launch!(gpu, c"vision_rope", n, 64, b, image.w as u32);
        if n <= 1024 {
            grid!(gpu, c"vision_attention", 16, n, 256, b, a, n as u32);
        } else {
            for first in (0..n).step_by(256) {
                poll()?;
                launch!(
                    gpu,
                    c"vision_attention_long",
                    16 * (n - first).min(256),
                    32,
                    b,
                    a,
                    n as u32,
                    first as u32
                );
            }
        }
        op.linear(&name("attn_out"), a, x, n, true, false)?;
        op.norm(&name("ln2"), x, a)?;
        op.linear(&name("ffn_up"), a, b, n, false, true)?;
        op.linear(&name("ffn_down"), b, x, n, true, false)?;
        match layer {
            0 => check("layer_out-0")?,
            26 => check("layer_out-26")?,
            _ => (),
        }
    }
    poll()?;
    op.norm("v.post_ln", x, a)?;
    op.linear("mm.0", a, b, n / 4, false, true)?;
    op.linear("mm.2", b, x, n / 4, false, false)?;
    let mut embedding = vec![0f32; n / 4 * 2048];
    x.read(&mut embedding)?;
    ensure!(
        embedding.iter().all(|v| v.is_finite()),
        "invalid HIP vision embedding"
    );
    image.embedding = embedding;
    image.backend = Some(Device::Gpu);
    Ok(())
}

type Trace<'a> = dyn FnMut(&str, &[f32]) -> Result<()> + 'a;
