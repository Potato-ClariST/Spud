//! Run on a matched published v2 pair and GGUF, once per quantization.
use anyhow::{Result, ensure};
use spud_format::graph::Role;
use spud_reference::{GgufSource, Pack, WeightSource};
use std::{env, path::PathBuf, time::Instant};

#[test]
#[ignore = "requires SPUD_TEST_GGUF and SPUD_TEST_MODEL from the same checkpoint"]
fn direct_matches_published_v2() -> Result<()> {
    let path = PathBuf::from(env::var("SPUD_TEST_MODEL")?);
    let gguf = PathBuf::from(env::var("SPUD_TEST_GGUF")?);
    let ple = path.with_extension("spudple");
    let start = Instant::now();
    let baseline = Pack::open(&path, true)?;
    eprintln!("Pack verify {:.3}s", start.elapsed().as_secs_f64());
    let direct = GgufSource::open(&gguf, Some(&ple))?;
    let a: &dyn WeightSource = &baseline;
    let b: &dyn WeightSource = &direct;
    let (v, g) = (a.inventory(), b.inventory());
    ensure!(a.spec() == b.spec() && v.graph_sha256 == g.graph_sha256);
    ensure!(v.tokenizer == g.tokenizer && v.features == g.features);
    ensure!(v.ple_sha256 == g.ple_sha256 && a.ple_encoding() == b.ple_encoding());
    ensure!(
        v.sources
            .iter()
            .map(|s| &s.sha256)
            .eq(g.sources.iter().map(|s| &s.sha256)),
        "GGUF source digest mismatch"
    );
    for text in [
        "Hello, world!",
        "香港繁體中文測試。",
        "fn main() { println!(\"hello\"); }",
    ] {
        let tokens = spud_chat::tokenizer::encode(&v.tokenizer, text)?;
        assert_eq!(tokens, spud_chat::tokenizer::encode(&g.tokenizer, text)?);
        eprintln!("{} tokens matched", tokens.len());
    }
    ensure!(v.tensors.len() == g.tensors.len());
    let mut left = vec![0u8; 4 << 20];
    let mut right = vec![0u8; 4 << 20];
    let mut matched = 0;
    for (t, u) in v.tensors.iter().zip(&g.tensors) {
        ensure!(
            t.name == u.name
                && t.dims == u.dims
                && t.role == u.role
                && t.layout == u.layout
                && t.encoding == u.encoding
                && t.stored_bytes == u.stored_bytes,
            "inventory mismatch at {}",
            t.name
        );
        if t.role == Role::Ple {
            // Both readers have verified the same pages and raw row digest.
            ensure!(t.sha256 == u.sha256);
        } else {
            let mut pos = 0;
            while pos < t.stored_bytes {
                let n = (t.stored_bytes - pos).min(left.len() as u64) as usize;
                a.read_range(t.offset + pos, &mut left[..n])?;
                b.read_range(u.offset + pos, &mut right[..n])?;
                ensure!(
                    left[..n] == right[..n],
                    "{} differs at chunk {}",
                    t.name,
                    pos
                );
                pos += n as u64;
            }
            matched += t.stored_bytes;
        }
    }
    eprintln!(
        "{} tensors matched, {matched} main bytes, verified PLE {}",
        g.tensors.len(),
        g.ple_sha256
    );
    Ok(())
}

/// Both timers start before the first header byte. Measure source validation
/// alone, with no DXGI queries, pinned allocations, engine startup or probes.
#[test]
#[ignore = "requires matched Qwen4 inputs and exclusive disk use"]
fn paired_source_verification() -> Result<()> {
    use spud_reference::Model;
    let path = PathBuf::from(env::var("SPUD_TEST_MODEL")?);
    let gguf = PathBuf::from(env::var("SPUD_TEST_GGUF")?);
    let ple = path.with_extension("spudple");
    let mut seen = [None; 2];
    for pair in 0..6 {
        for direct in [pair % 2 == 1, pair % 2 == 0] {
            let (source, file, pages) = if direct {
                ("gguf", &gguf, Some(ple.as_path()))
            } else {
                ("v2", &path, None)
            };
            let start = Instant::now();
            let mut model = Model::open_with_ple(file, pages, false)?;
            model.verify_for_serving()?;
            let elapsed = start.elapsed().as_secs_f64();
            ensure!(model.is_gguf() == direct);
            let id = model.directory_digest;
            ensure!(*seen[usize::from(direct)].get_or_insert(id) == id);
            eprintln!(
                "Verified source {}",
                serde_json::json!({"pair":pair+1, "source":source, "open_and_verify_s":elapsed})
            );
        }
    }
    Ok(())
}
