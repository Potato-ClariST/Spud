use super::*;
impl Projector {
    pub fn video(&self) -> bool {
        self.muse && self.weights.entries.contains_key("v.patch_embd.weight.1")
    }

    pub fn append(
        &self,
        images: &mut Vec<Image>,
        (url, second): (&str, Option<&str>),
        ids: &mut Vec<u32>,
        max: usize,
        budget: &mut Budget,
    ) -> Result<()> {
        use image_crate::ImageDecoder;
        let video = second.is_some();
        ensure!(
            !video || self.video(),
            "video requires a Muse projector with separate temporal weights"
        );
        let digest: [u8; 32] = if let Some(other) = second {
            let mut hash = Sha256::new();
            hash.update(b"video-pair");
            hash.update(url.len().to_le_bytes());
            hash.update(url);
            hash.update(other);
            hash.finalize().into()
        } else {
            Sha256::digest(url.as_bytes()).into()
        };
        let max = if video { max.min(256) } else { max };
        let cached = budget.take(digest);
        let mut decoder = None;
        let (w, h) = if let Some(hit) = &cached {
            (hit.w, hit.h)
        } else {
            let input = image::decoder(url)?;
            let (a, b) = input.dimensions();
            decoder = Some(input);
            grid(a, b, max, self.muse)?
        };
        let separators = if self.muse { 0 } else { h - 1 };
        let slots = w * h + separators + if self.muse && !video { 2 } else { 1 };
        budget.reserve(
            ids.len(),
            slots,
            w * h * 28 * 28 * 3 * (1 + usize::from(video)) + (w * h + separators) * self.h * 4,
        )?;
        if self.muse && !video {
            ids.push(200080);
        }
        if let Some(mut hit) = cached {
            hit.start = ids.len();
            images.push(hit);
        } else {
            let src = image::decode(decoder.context("missing image")?)?;
            let rgb = imageops::resize(
                &src,
                (w * 28) as u32,
                (h * 28) as u32,
                if self.muse {
                    imageops::FilterType::Lanczos3
                } else {
                    imageops::FilterType::CatmullRom
                },
            );
            let second = if let Some(other) = second {
                let next = image::decoder(other)?;
                ensure!(
                    next.dimensions() == src.dimensions(),
                    "video frame dimensions changed within a pair"
                );
                Some(imageops::resize(
                    &image::decode(next)?,
                    (w * 28) as u32,
                    (h * 28) as u32,
                    imageops::FilterType::Lanczos3,
                ))
            } else {
                None
            };
            images.push(Image {
                second,
                start: ids.len(),
                w,
                h,
                digest,
                rgb,
                embedding: vec![],
                backend: None,
            });
        }
        for y in 0..h {
            if y > 0 && !self.muse {
                ids.push(12);
            }
            ids.extend(std::iter::repeat_n(
                if video {
                    200091
                } else if self.muse {
                    200092
                } else {
                    10
                },
                w,
            ));
        }
        if !video {
            ids.push(if self.muse { 200081 } else { 13 });
        }
        Ok(())
    }
}
