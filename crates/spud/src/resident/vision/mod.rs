//! CPU and HIP implementations of the Qwen vision graph in llama.cpp 65c9b158
//! (tools/mtmd/models/qwen3vl.cpp). Keep only one dense projection in
//! memory at a time so a vision pack needs no permanent extra VRAM.
use super::{Gpu, Span};
use crate::ops::rope::{Prefix, Stripe};
use ::image as image_crate;
use ::image::{ImageFormat, ImageReader, RgbImage, imageops};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use spud_format::{
    graph::Role,
    layout::{Encoding, Layout},
};
#[cfg(test)]
use spud_reference::Model;
use std::io::{Cursor, Read, Seek, SeekFrom};
mod device;
mod external;
pub(super) use external::Projector;

include!("report.rs");

impl Device {
    fn select(self, need: usize, available: usize) -> Result<Self> {
        if self == Self::Cpu {
            return Ok(self);
        }
        ensure!(
            need <= available,
            "GPU vision requires {need} scratch bytes, only {available} available. Increase --prefill-chunk or explicitly select --vision-device cpu"
        );
        Ok(Self::Gpu)
    }
}

const D: usize = 1152;
const H: usize = 72;
pub(super) const FULL_HD: usize = usize::MAX - 1;
pub(super) const QWEN_NATIVE: usize = 16384;
pub(super) const NATIVE: usize = usize::MAX;
const PATCH: usize = 16;

pub(super) fn supported(pack: &dyn spud_reference::WeightSource) -> bool {
    pack.spec().vision.is_some()
        && pack
            .inventory()
            .tensors
            .iter()
            .filter(|t| t.role == Role::Vision)
            .all(|t| {
                t.layout == Layout::DenseLe
                    && spud_format::capabilities::vision_encoding(t.encoding)
            })
}

mod cache;
mod cpu;
mod image;
#[cfg(test)]
use cache::uncached_rows;
pub(super) use cache::{merge_images, reusable_images};
use cpu::*;
pub(super) use image::*;
// Physical cache indices always advance by one. Rotary positions instead
// advance by max(width,height) over each two-dimensional image grid.
impl Gpu {
    pub(super) fn inject_images(&self, start: usize, n: usize, streams: Span) -> Result<()> {
        for image in &self.images {
            let begin = start.max(image.start);
            let end = (start + n).min(image.end());
            if begin >= end {
                continue;
            }
            let mut wide = Vec::with_capacity((end - begin) * 8192);
            for i in begin..end {
                let offset = (i - image.start) * 2048;
                for _ in 0..4 {
                    wide.extend_from_slice(&image.embedding[offset..offset + 2048]);
                }
            }
            self.upload(
                "vision.h2d",
                streams.floats((begin - start) * 8192, wide.len()),
                &wide,
            )?;
        }
        Ok(())
    }
    pub(super) fn rotate(
        &self,
        x: Span,
        heads: usize,
        rows: usize,
        stride: u32,
        pos: u32,
    ) -> Result<()> {
        let step = if heads == 1 { 4usize } else { 1 };
        let mut i = 0;
        while i < rows {
            let at = pos as usize + i * step;
            let mut offset = 0;
            let mut end = rows;
            let mut grid = None;
            for image in &self.images {
                if at >= image.end() {
                    offset += image.w * image.h - image.w.max(image.h);
                    continue;
                }
                let stop = if at < image.start {
                    image.start
                } else {
                    grid = Some(image);
                    image.end()
                };
                end = end.min(i + (stop - at).div_ceil(step));
                break;
            }
            let size = heads * stride as usize;
            let data = x.floats(i * size, (end - i) * size);
            let stripe = match grid {
                Some(img) => Stripe::Image {
                    base: img.start - offset,
                    first: at - img.start,
                    width: img.w,
                },
                None => Stripe::Text { first: at - offset },
            };
            Prefix {
                heads,
                rows: end - i,
                stride: stride as usize,
                step,
            }
            .apply(self, data, stripe)?;
            i = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
