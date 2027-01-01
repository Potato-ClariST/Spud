//! Local, opt-in aggregate usage by logical layer and expert. A profile
//! contains only a manifest digest and fixed-size counters. No route order.
use anyhow::{Result, ensure};
use std::{
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"SPUDHST1";

const MAX_ROWS: u32 = 1 << 20;

pub(in crate::resident) struct Counts {
    path: PathBuf,
    model: [u8; 32],
    counts: Vec<u32>,
    width: usize,
    top_k: u32,
}

impl Counts {
    pub(in crate::resident) fn load(
        root: &Path,
        model: [u8; 32],
        clear: bool,
        spec: &spud_format::ModelSpec,
    ) -> Result<Self> {
        spec.validate()?;
        ensure!(spec.num_experts() != 0, "expert history needs a MoE model");
        let width = spec.num_experts();
        let top_k = spec.top_k() as u32;
        let bytes = 40 + spec.expert_count() * 4;
        let path = root.join(format!("{}.counts", hex::encode(model)));
        let mut history = Self {
            path,
            model,
            counts: vec![0; spec.expert_count()],
            width,
            top_k,
        };
        if clear {
            match fs::remove_file(&history.path) {
                Ok(()) => (),
                Err(err) if err.kind() == ErrorKind::NotFound => (),
                Err(err) => return Err(err.into()),
            }
            return Ok(history);
        }
        let file = match File::open(&history.path) {
            Ok(file) => file,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(history),
            Err(err) => return Err(err.into()),
        };
        let mut data = Vec::with_capacity(bytes + 1);
        file.take(bytes as u64 + 1).read_to_end(&mut data)?;
        if let Some(counts) = decode(&data, &model, spec) {
            history.counts = counts;
        } else {
            eprintln!("Ignoring invalid expert counts");
        }
        Ok(history)
    }

    pub(in crate::resident) fn counts(&self) -> &[u32] {
        &self.counts
    }

    #[cfg(feature = "matrix-trial")]
    pub(in crate::resident) fn width(&self) -> usize {
        self.width
    }

    #[cfg(feature = "matrix-trial")]
    pub(in crate::resident) fn blend(&self, scores: &mut [Vec<u32>], cap: u32) {
        for (dst, hits) in scores.iter_mut().zip(self.counts.chunks_exact(self.width)) {
            let rows = hits.iter().map(|&v| u64::from(v)).sum::<u64>() / u64::from(self.top_k);
            if rows == 0 {
                continue;
            }
            for (score, &n) in dst.iter_mut().zip(hits) {
                let mass = u64::from(n) * 256 * rows.min(u64::from(cap)) / rows;
                *score = score.saturating_add(mass as u32);
            }
        }
    }

    pub(in crate::resident) fn accumulate(&mut self, rows: &[Vec<u32>], min: u32) -> Result<()> {
        ensure!(
            rows.len() * self.width == self.counts.len()
                && rows.iter().all(|r| r.len() == self.width)
        );
        // Bound stale mass and write traffic. Only sufficiently large
        // batches of fresh logical routes contribute. Never learn from our prior.
        if rows[0].iter().sum::<u32>() < min * self.top_k {
            return Ok(());
        }
        for (count, &hits) in self.counts.iter_mut().zip(rows.iter().flatten()) {
            *count += hits;
        }
        if self
            .counts
            .chunks_exact(self.width)
            .any(|layer| layer.iter().sum::<u32>() > self.top_k.saturating_mul(MAX_ROWS))
        {
            for count in &mut self.counts {
                *count /= 2;
            }
        }
        let mut bytes = Vec::with_capacity(40 + self.counts.len() * 4);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&self.model);
        for n in &self.counts {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
        fs::create_dir_all(self.path.parent().unwrap())?;
        let temp = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut file = File::create_new(&temp)?;
        let result = file.write_all(&bytes);
        drop(file);
        if let Err(err) = result.and_then(|_| fs::rename(&temp, &self.path)) {
            let _ = fs::remove_file(temp);
            return Err(err.into());
        }
        Ok(())
    }
}

fn decode(data: &[u8], model: &[u8; 32], spec: &spud_format::ModelSpec) -> Option<Vec<u32>> {
    if data.len() != 40 + spec.expert_count() * 4 || &data[..8] != MAGIC || &data[8..40] != model {
        return None;
    }
    let counts: Vec<_> = data[40..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    for layer in counts.chunks_exact(spec.num_experts()) {
        let sum = layer.iter().map(|&n| u64::from(n)).sum::<u64>();
        if sum == 0
            || sum > spec.top_k() as u64 * u64::from(MAX_ROWS)
            || layer
                .iter()
                .any(|&n| u64::from(n) * spec.top_k() as u64 > sum + spec.num_experts() as u64)
        {
            return None;
        }
    }
    Some(counts)
}

#[cfg(test)]
mod tests;
