use super::*;
pub(super) fn uncached_rows(images: &[Image], mode: Device) -> usize {
    images
        .iter()
        .filter(|im| !im.cached_for(mode))
        .map(|im| im.w * im.h * 4)
        .max()
        .unwrap_or(0)
}

pub(in crate::resident) fn reusable_images(
    prior: &[Image],
    images: &[Image],
    mode: Device,
) -> usize {
    prior
        .iter()
        .zip(images)
        .take_while(|(old, new)| old.matches(new) && old.cached_for(mode))
        .count()
}

pub(in crate::resident) fn merge_images(
    prior: &mut Vec<Image>,
    images: Vec<Image>,
    live: Option<usize>,
    mode: Device,
) -> bool {
    let common = reusable_images(prior, &images, mode);
    let compatible = common == prior.len()
        && !images
            .get(common)
            .is_some_and(|new| live.is_some_and(|pos| new.start <= pos));
    prior.truncate(common);
    prior.extend(images.into_iter().skip(common));
    compatible
}

impl Image {
    pub(in crate::resident) fn projected(&self) -> bool {
        self.cached_for(Device::Gpu)
    }

    pub(super) fn cached_for(&self, mode: Device) -> bool {
        !self.embedding.is_empty()
            && self.backend.is_some_and(|actual| {
                mode == actual || mode == Device::Auto && actual == Device::Gpu
            })
    }
    pub(super) fn release_pixels(&mut self) {
        debug_assert!(!self.embedding.is_empty());
        self.rgb = RgbImage::new(0, 0);
        self.second = None;
    }
}
impl crate::resident::Runtime {
    pub(in crate::resident) fn vision_plan(
        &self,
        pack: &dyn spud_reference::WeightSource,
        images: &[Image],
        mode: Device,
    ) -> Result<(Device, usize)> {
        let rows = uncached_rows(images, mode);
        if rows == 0 || mode == Device::Cpu {
            return Ok((Device::Cpu, 0));
        }
        let need = device::required(pack, rows);
        let selected = mode.select(need, self.recalled_scratch_bytes())?;
        Ok((selected, if selected == Device::Gpu { need } else { 0 }))
    }

    pub(in crate::resident) fn encode_images(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        requested: Device,
        mut poll: impl FnMut() -> Result<()> + Send,
    ) -> Result<Option<Report>> {
        if self.gpu.images.is_empty() {
            return Ok(None);
        }
        if self.gpu.images.iter().all(|i| i.cached_for(requested)) {
            return Ok(Some(Report {
                requested,
                device: "cached",
                fallback: false,
                workspace_bytes: 0,
                encode_s: 0.,
            }));
        }
        let start = std::time::Instant::now();
        ensure!(
            self.gpu
                .images
                .iter()
                .all(|i| i.cached_for(requested) || !i.rgb.as_raw().is_empty()),
            "vision backend changed without fresh pixels"
        );
        let (selected, workspace_bytes) = self.vision_plan(pack, &self.gpu.images, requested)?;
        if selected == Device::Gpu {
            // Previously lent scratch can contain expert copies. Invalidate
            // their views before the first upload and fence even on cancel.
            self.recall()?;
            let mut uploads = device::Uploads::new(pack)?;
            let mut images = std::mem::take(&mut self.gpu.images);
            let result = images
                .iter_mut()
                .filter(|i| !i.cached_for(requested))
                .try_for_each(|image| {
                    device::encode(
                        &self.gpu,
                        self.scratch,
                        pack,
                        &mut uploads,
                        image,
                        &mut poll,
                        None,
                    )?;
                    image.release_pixels();
                    Ok::<_, anyhow::Error>(())
                });
            self.gpu.images = images;
            self.gpu.sync()?;
            result?;
        } else {
            let images = &mut self.gpu.images;
            self.pool.install(move || {
                for image in images {
                    if !image.cached_for(requested) {
                        image.encode(pack, &mut poll, |_, _| Ok(()))?;
                        image.release_pixels();
                    }
                }
                Ok::<_, anyhow::Error>(())
            })?;
        }
        Ok(Some(Report {
            requested,
            device: if selected == Device::Gpu {
                "gpu"
            } else {
                "cpu"
            },
            fallback: requested == Device::Auto && selected == Device::Cpu,
            workspace_bytes,
            encode_s: start.elapsed().as_secs_f64(),
        }))
    }
}
