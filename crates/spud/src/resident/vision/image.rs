use super::*;
pub(in crate::resident) struct Image {
    pub(super) start: usize,
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) digest: [u8; 32],
    pub(super) rgb: RgbImage,
    pub(super) second: Option<RgbImage>,
    pub(super) embedding: Vec<f32>,
    pub(super) backend: Option<Device>,
}

pub(super) fn fit(w: u32, h: u32, limit: usize) -> (u32, u32) {
    if limit != FULL_HD {
        return (w, h);
    }
    let scale = (w.max(h) as f64 / 1920.)
        .max(w.min(h) as f64 / 1080.)
        .max(1.);
    let side = |x: u32| ((x as f64 / scale).round_ties_even() as u32).max(1);
    (side(w), side(h))
}

#[cfg(test)]
pub(super) fn grid_size(w: u32, h: u32) -> Result<(usize, usize)> {
    bounded_grid(w, h, FULL_HD)
}

pub(super) fn bounded_grid(w: u32, h: u32, max_tokens: usize) -> Result<(usize, usize)> {
    ensure!(
        matches!(max_tokens, NATIVE | FULL_HD) || (8..=QWEN_NATIVE).contains(&max_tokens),
        "unsupported vision token limit"
    );
    ensure!(
        w > 0 && h > 0 && w.max(h) <= 8192 && u64::from(w) * u64::from(h) <= 16_777_216,
        "image exceeds 8192 pixels per side or 16 megapixels"
    );
    ensure!(w.max(h) <= w.min(h) * 64, "image aspect ratio exceeds 64:1");
    let (w, h) = fit(w, h, max_tokens);
    let min_area = if max_tokens == NATIVE { 64. } else { 8. };
    let max_tokens = max_tokens.min(QWEN_NATIVE);
    let (x, y) = (w as f64 / 32., h as f64 / 32.);
    let area = x.round_ties_even() * y.round_ties_even();
    let (a, b) = if area > max_tokens as f64 {
        let scale = (max_tokens as f64 / (x * y)).sqrt();
        ((x * scale).floor(), (y * scale).floor())
    } else if area < min_area {
        let scale = (min_area / (x * y)).sqrt();
        ((x * scale).ceil(), (y * scale).ceil())
    } else {
        (x.round_ties_even(), y.round_ties_even())
    };
    let (mut a, mut b) = ((a as usize).max(1), (b as usize).max(1));
    if a * b > max_tokens {
        if a >= b {
            a = max_tokens / b;
        } else {
            b = max_tokens / a;
        }
    }
    ensure!(a > 0 && b > 0 && a * b <= max_tokens);
    Ok((a, b))
}

/// Bound the retained resized pixels and projected rows across this turn.
/// The decoder's per-file allocation limits and worker headroom still apply.
pub(in crate::resident) struct Budget {
    remaining: usize,
    prompt: usize,
    prior_bytes: usize,
    previous: std::collections::HashMap<[u8; 32], Vec<Image>>,
}

impl Budget {
    pub fn new(prompt: usize) -> Self {
        Self {
            remaining: crate::plan::VISION_HOST as usize,
            prompt,
            previous: Default::default(),
            prior_bytes: 0,
        }
    }

    // A direct worker owns a single immutable model/projector, GPU backend
    // and resolution policy. Move last turn's features, never copy them.
    pub(in crate::resident) fn reuse(&mut self, previous: Vec<Image>) {
        for image in previous {
            if image.cached_for(Device::Gpu) {
                self.prior_bytes += image.embedding.len() * 4;
                self.previous.entry(image.digest).or_default().push(image);
            }
        }
    }
    pub(super) fn take(&mut self, digest: [u8; 32]) -> Option<Image> {
        let image = self.previous.get_mut(&digest)?.pop()?;
        self.prior_bytes -= image.embedding.len() * 4;
        Some(image)
    }
    pub(super) fn reserve(&mut self, used: usize, slots: usize, bytes: usize) -> Result<()> {
        ensure!(
            used <= self.prompt && slots <= self.prompt - used,
            "images and text exceed the available prompt budget ({} tokens)",
            self.prompt
        );
        if bytes.saturating_add(self.prior_bytes) > self.remaining {
            self.previous.clear();
            self.prior_bytes = 0;
        }
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .context("images exceed the 512 MiB budget for resized pixels and embeddings")?;
        Ok(())
    }
}

pub(in crate::resident) fn append(
    images: &mut Vec<Image>,
    url: &str,
    ids: &mut Vec<u32>,
) -> Result<()> {
    append_bounded(images, url, ids, FULL_HD, &mut Budget::new(usize::MAX))
}

pub(in crate::resident) fn append_bounded(
    images: &mut Vec<Image>,
    url: &str,
    ids: &mut Vec<u32>,
    max_tokens: usize,
    budget: &mut Budget,
) -> Result<()> {
    use image_crate::ImageDecoder;
    let decoder = decoder(url)?;
    let (w, h) = bounded_grid(decoder.dimensions().0, decoder.dimensions().1, max_tokens)?;
    budget.reserve(ids.len(), w * h + 2, w * h * (32 * 32 * 3 + 2048 * 4))?;
    let src = decode(decoder)?;
    let rgb = imageops::resize(
        &src,
        (w * 32) as u32,
        (h * 32) as u32,
        imageops::FilterType::CatmullRom,
    );
    ids.push(248053);
    images.push(Image {
        start: ids.len(),
        w,
        h,
        digest: Sha256::digest(url.as_bytes()).into(),
        rgb,
        second: None,
        embedding: vec![],
        backend: None,
    });
    ids.extend(std::iter::repeat_n(248056, w * h));
    ids.push(248054);
    Ok(())
}

// A hit contributes only its placeholders here. merge_images retains the
// original GPU/CPU embedding after checking this exact ordered prefix.
pub(in crate::resident) fn reuse_prefix(
    prior: &Image,
    mode: Device,
    url: &str,
    ids: &mut Vec<u32>,
    budget: &mut Budget,
) -> Result<Option<Image>> {
    let digest: [u8; 32] = Sha256::digest(url.as_bytes()).into();
    if prior.start != ids.len() + 1 || prior.digest != digest || !prior.cached_for(mode) {
        return Ok(None);
    }
    let (w, h) = (prior.w, prior.h);
    budget.reserve(ids.len(), w * h + 2, w * h * (32 * 32 * 3 + 2048 * 4))?;
    ids.push(248053);
    let image = Image {
        start: ids.len(),
        w,
        h,
        digest,
        rgb: RgbImage::new(0, 0),
        second: None,
        embedding: vec![],
        backend: None,
    };
    ids.extend(std::iter::repeat_n(248056, w * h));
    ids.push(248054);
    Ok(Some(image))
}

impl Image {
    pub fn matches(&self, b: &Image) -> bool {
        (self.start, self.w, self.h, self.digest) == (b.start, b.w, b.h, b.digest)
    }
    pub(super) fn end(&self) -> usize {
        self.start + self.w * self.h
    }
    pub(super) fn patch(&self, i: usize) -> (usize, usize) {
        (i / 4 % self.w * 2 + i % 2, i / 4 / self.w * 2 + i / 2 % 2)
    }

    pub(super) fn pixels(&self) -> Vec<f32> {
        let n = self.w * self.h * 4;
        let mut pixels = Vec::with_capacity(n * 768);
        for i in 0..n {
            let (x, y) = self.patch(i);
            for c in 0..3 {
                for v in 0..PATCH {
                    for u in 0..PATCH {
                        let p = self
                            .rgb
                            .get_pixel((PATCH * x + u) as u32, (PATCH * y + v) as u32);
                        pixels.push(p[c] as f32 / 127.5 - 1.);
                    }
                }
            }
        }
        pixels
    }
}
pub(in crate::resident) fn prompt(
    pack: &dyn spud_reference::WeightSource,
    path: &std::path::Path,
    question: &str,
    external: Option<&Projector>,
) -> Result<(Vec<u32>, Vec<Image>)> {
    ensure!(
        external.is_some() || supported(pack),
        "convert with --mmproj mmproj-BF16.gguf for image input"
    );
    let mut bytes = vec![];
    std::fs::File::open(path)?
        .take((6 << 20) + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 6 << 20, "image file exceeds 6 MiB");
    let mime = match image_crate::guess_format(&bytes)? {
        ImageFormat::Jpeg => "jpeg",
        ImageFormat::Png => "png",
        _ => bail!("use a PNG or JPEG image"),
    };
    let url = format!("data:image/{mime};base64,{}", STANDARD.encode(bytes));
    let mut request = serde_json::from_value(serde_json::json!({
        "reasoning_effort": if external.is_some() { "low" } else { "off" },
        "messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}},
            {"type":"text","text":question}
        ]}]
    }))?;
    let mut images = vec![];
    let encoder = crate::chat::Encoder::for_model(pack.spec(), &pack.inventory().tokenizer)?;
    let prompt = encoder.encode_with(&mut request, |url, ids| match external {
        Some(p) => p.append(
            &mut images,
            (url, None),
            ids,
            FULL_HD,
            &mut Budget::new(usize::MAX),
        ),
        None => append(&mut images, url, ids),
    })?;
    Ok((prompt.ids, images))
}

pub(super) fn decoder(url: &str) -> Result<impl image_crate::ImageDecoder + use<>> {
    let (mime, b64) = url
        .split_once(',')
        .context("use a base64 PNG or JPEG data URL")?;
    let format = match mime {
        "data:image/png;base64" => ImageFormat::Png,
        "data:image/jpeg;base64" => ImageFormat::Jpeg,
        _ => bail!("use a base64 PNG or JPEG data URL"),
    };
    let bytes = STANDARD.decode(b64).context("invalid image base64")?;
    ensure!(
        image_crate::guess_format(&bytes).ok() == Some(format),
        "invalid image type"
    );
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image_crate::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(160 << 20);
    reader.limits(limits);
    let decoder = reader
        .into_decoder()
        .context("invalid or oversized image header")?;
    use image_crate::ImageDecoder;
    let (width, height) = decoder.dimensions();
    ensure!(
        width > 0 && height > 0 && u64::from(width) * u64::from(height) <= 16 * 1024 * 1024,
        "oversized image"
    );
    Ok(decoder)
}

pub(super) fn decode(decoder: impl image_crate::ImageDecoder) -> Result<RgbImage> {
    let src = image_crate::DynamicImage::from_decoder(decoder)
        .context("invalid image data")?
        .into_rgb8();
    Ok(src)
}
