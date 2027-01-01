use super::*;
pub(in crate::resident) struct Image {
    pub(super) start: usize,
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) digest: [u8; 32],
    pub(super) rgb: RgbImage,
    pub(super) embedding: Vec<f32>,
    pub(super) backend: Option<Device>,
}

#[cfg(test)]
pub(super) fn grid_size(w: u32, h: u32) -> Result<(usize, usize)> {
    bounded_grid(w, h, MAX_TOKENS)
}

pub(super) fn bounded_grid(w: u32, h: u32, max_tokens: usize) -> Result<(usize, usize)> {
    ensure!(
        (8..=MAX_TOKENS).contains(&max_tokens),
        "unsupported vision token limit"
    );
    ensure!(
        w > 0 && h > 0 && w.max(h) <= 8192 && u64::from(w) * u64::from(h) <= 16_777_216,
        "image exceeds 8192 pixels per side or 16 megapixels"
    );
    ensure!(w.max(h) <= w.min(h) * 64, "image aspect ratio exceeds 64:1");
    let (x, y) = (w as f64 / 32., h as f64 / 32.);
    let area = x.round_ties_even() * y.round_ties_even();
    let (a, b) = if area > max_tokens as f64 {
        let scale = (max_tokens as f64 / (x * y)).sqrt();
        ((x * scale).floor(), (y * scale).floor())
    } else if area < 8. {
        let scale = (8. / (x * y)).sqrt();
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

pub(in crate::resident) fn append(
    images: &mut Vec<Image>,
    url: &str,
    ids: &mut Vec<u32>,
) -> Result<()> {
    append_bounded(images, url, ids, MAX_TOKENS)
}

pub(in crate::resident) fn append_bounded(
    images: &mut Vec<Image>,
    url: &str,
    ids: &mut Vec<u32>,
    max_tokens: usize,
) -> Result<()> {
    ensure!(
        images.len() < MAX_IMAGES,
        "at most four images per conversation"
    );
    let src = decode(url)?;
    let (w, h) = bounded_grid(src.width(), src.height(), max_tokens)?;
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
        digest: Sha256::digest(rgb.as_raw()).into(),
        rgb,
        embedding: vec![],
        backend: None,
    });
    ids.extend(std::iter::repeat_n(248056, w * h));
    ids.push(248054);
    Ok(())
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
        Some(p) => p.append(&mut images, url, ids, MAX_TOKENS),
        None => append(&mut images, url, ids),
    })?;
    Ok((prompt.ids, images))
}

pub(super) fn decode(url: &str) -> Result<RgbImage> {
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
    let mut reader = ImageReader::with_format(Cursor::new(&bytes), format);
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
    let src = image_crate::DynamicImage::from_decoder(decoder)
        .context("invalid image data")?
        .into_rgb8();
    Ok(src)
}
