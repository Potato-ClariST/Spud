use super::*;

#[target_feature(enable = "avx2,f16c")]
unsafe fn q8_block(src: &[u8; 34], dst: &mut [f32; 32]) {
    use std::arch::x86_64::*;
    let bits = u16::from_le_bytes([src[0], src[1]]);
    let scale = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32))));
    for i in (0..32).step_by(8) {
        // SAFETY: four non-overlapping 8-byte reads and 8-float writes.
        unsafe {
            let bytes = _mm_loadl_epi64(src.as_ptr().add(i + 2).cast());
            let values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(scale, values));
        }
    }
}

pub(super) fn decode_block(enc: Encoding, src: &[u8], dst: &mut [f32]) -> Result<()> {
    if enc == Encoding::Q8_0 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")
    {
        unsafe { q8_block(src.try_into()?, dst.try_into()?) };
        Ok(())
    } else {
        quant::block(enc, src, dst)
    }
}

// Borrow only immutable cache data. No HIP handles or native reader
// pointers are shared by the Rayon decode tasks.
pub(super) struct Decoder<'a> {
    pub(super) batch: usize,
    pub(super) tags: &'a [u32],
    pub(super) cache: &'a [u8],
    pub(super) row_tags: &'a [u32],
    pub(super) decoded: &'a [[f32; 128]],
    pub(super) positions: &'a HashMap<u32, usize>,
    pub(super) encoding: Encoding,
    pub(super) line: usize,
    pub(super) per: usize,
}

impl Decoder<'_> {
    pub(super) fn decode_serial(
        &self,
        rows: &[u64],
        pages: &[&[u8]],
        out: &mut [f32],
    ) -> Result<()> {
        self.decode_impl(rows, pages, out, false)
    }
    pub(super) fn decode(&self, rows: &[u64], pages: &[&[u8]], out: &mut [f32]) -> Result<()> {
        self.decode_impl(rows, pages, out, true)
    }
    pub(super) fn decode_impl(
        &self,
        rows: &[u64],
        pages: &[&[u8]],
        out: &mut [f32],
        parallel: bool,
    ) -> Result<()> {
        use rayon::prelude::*;
        let decode = |(&row, dst): (&u64, &mut [f32])| -> Result<()> {
            if !self.row_tags.is_empty()
                && let Some(i) = lookup(self.row_tags, row as u32)
            {
                dst.copy_from_slice(&self.decoded[i]);
                return Ok(());
            }
            let p = (row as usize / self.per) as u32;
            let page = if let Some(slot) = lookup(self.tags, p) {
                &self.cache[slot * PAGE..]
            } else {
                let i = self.positions[&p];
                &pages[i / self.batch][i % self.batch * PAGE..]
            };
            let offset = row as usize % self.per * self.line;
            let (elements, bytes) = self.encoding.block();
            for (src, dst) in page[offset..offset + self.line]
                .chunks_exact(bytes)
                .zip(dst.chunks_exact_mut(elements))
            {
                decode_block(self.encoding, src, dst)?;
            }
            ensure!(dst.iter().all(|v| v.is_finite()), "nonfinite PLE");
            Ok(())
        };
        if !parallel || rows.len() < 128 {
            rows.iter()
                .zip(out.as_chunks_mut::<128>().0)
                .try_for_each(|(row, dst)| decode((row, dst)))
        } else {
            rows.par_iter()
                .zip_eq(out.par_chunks_exact_mut(128))
                .with_min_len(64)
                .try_for_each(decode)
        }
    }
}
