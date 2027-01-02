use super::*;

impl Projector {
    pub fn storage_bytes(&self) -> (u64, Option<u64>) {
        (
            self.weights.entries.values().map(|e| e.bytes).sum(),
            self.weights.file.metadata().ok().map(|m| m.len()),
        )
    }

    pub fn open(path: &Path, spec: &ModelSpec) -> Result<Self> {
        let weights = Weights::open(path)?;
        let meta = &weights.meta;
        let muse = spec.family_id == spud_format::families::muse::ID;
        let (d, f, h, layers) = if muse {
            (1536, 8960, 6656, 50)
        } else {
            (2048, 6144, 3072, 30)
        };
        let kind = meta
            .get("clip.vision.projector_type")
            .or_else(|| meta.get("clip.projector_type"));
        ensure!(
            meta.get("clip.has_vision_encoder") == Some(&serde_json::json!(true))
                && kind.and_then(|v| v.as_str())
                    == Some(if muse { "muse-glimmer-1.5" } else { "pixtral" })
                && (muse || spec.is_nemochonk())
                && h == spec.hidden_size,
            "projector and target are incompatible"
        );
        for (name, n) in [
            ("projection_dim", h),
            ("patch_size", 14),
            ("embedding_length", d),
            ("feed_forward_length", f),
            ("block_count", layers),
            ("attention.head_count", 16),
            ("spatial_merge_size", 2),
        ] {
            ensure!(
                meta.get(&format!("clip.vision.{name}"))
                    .and_then(|v| v.as_u64())
                    == Some(n as u64),
                "bad vision {name}"
            );
        }
        let channel = |name: &str| -> Result<[f32; 3]> {
            Ok(serde_json::from_value(
                meta.get(name)
                    .context("missing pixel normalization")?
                    .clone(),
            )?)
        };
        let mean = channel("clip.vision.image_mean")?;
        let std = channel("clip.vision.image_std")?;
        ensure!(mean.iter().all(|v| v.is_finite()) && std.iter().all(|&v| v.is_finite() && v > 0.));
        let matrix = |name: &str, k: usize, n: usize| -> Result<()> {
            weights.check(&format!("{name}.weight"), &[k, n], &[Q8_0, F16, F32])?;
            Ok(())
        };
        let vector = |name: &str, n: usize| -> Result<()> {
            weights.check(name, &[n], &[F32])?;
            Ok(())
        };
        let norm = |name: &str| -> Result<()> {
            vector(&format!("{name}.weight"), d)?;
            if muse {
                vector(&format!("{name}.bias"), d)?;
            }
            Ok(())
        };
        weights.check("v.patch_embd.weight", &[14, 14, 3, d], &[F16, F32])?;
        if muse && weights.entries.contains_key("v.patch_embd.weight.1") {
            weights.check("v.patch_embd.weight.1", &[14, 14, 3, d], &[F16, F32])?;
        }
        norm("v.pre_ln")?;
        for i in 0..layers {
            for name in ["ln1", "ln2"] {
                norm(&format!("v.blk.{i}.{name}"))?;
            }
            for (name, k, n) in [
                ("attn_q", d, d),
                ("attn_k", d, d),
                ("attn_v", d, d),
                ("attn_out", d, d),
                ("ffn_up", d, f),
                ("ffn_down", f, d),
            ] {
                let key = format!("v.blk.{i}.{name}");
                matrix(&key, k, n)?;
                if muse {
                    vector(&format!("{key}.bias"), n)?;
                }
            }
            if !muse {
                matrix(&format!("v.blk.{i}.ffn_gate"), d, f)?;
            }
        }
        if muse {
            norm("v.post_ln")?;
            weights.check("v.position_embd.weight", &[d, 1024], &[F32])?;
            matrix("mm.0", 4 * d, 4096)?;
            matrix("mm.1", 4096, 4096)?;
            matrix("mm.2", 4096, h)?;
        } else {
            vector("mm.input_norm.weight", d)?;
            vector("v.token_embd.img_break", h)?;
            matrix("mm.patch_merger", 4 * d, d)?;
            matrix("mm.1", d, h)?;
            matrix("mm.2", h, h)?;
        }
        let stage = weights
            .entries
            .values()
            .map(|e| e.bytes as usize)
            .max()
            .context("empty projector")?;
        ensure!(stage <= 128 << 20);
        Ok(Self {
            weights,
            muse,
            d,
            f,
            h,
            layers,
            mean,
            std,
            stage,
        })
    }
}
