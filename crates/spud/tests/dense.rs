mod common;
use anyhow::Result;
use serde_json::json;
use spud_chat::{
    chat::{Encoder, Request},
    tokenizer::Tokenizer,
};
use spud_reference::{Pack, WeightSource, dense::DenseModel};
#[test]
fn no_ple_explicit_bpe_chatml_and_reference() -> Result<()> {
    let root = common::Fixture::new()?;
    let path = root.0.join("dense.spud");
    common::write_model(&path, b'x')?;
    assert!(!path.with_extension("spudple").exists());
    let pack = Pack::open(&path, true)?;
    let mut no_ple = spud_format::read_manifest(&mut std::fs::File::open(&path)?)?;
    let mut header = [0; 8];
    pack.read_range(16, &mut header)?;
    let offset = u64::from_le_bytes(header);
    no_ple.validate(offset)?;
    no_ple.ple_sha256 = "a".repeat(64);
    assert!(no_ple.validate(offset).is_err());
    drop(no_ple);
    let source: &dyn WeightSource = &pack;
    assert!(source.inventory().ple.is_none());
    assert_eq!(source.spec().num_experts(), 0);
    assert_eq!(source.spec().num_layers, 2);
    assert_eq!(source.tensor("blk.1.attn_k.weight")?.dims, [512, 128]);
    let mut ids = vec![];
    Tokenizer::new(&pack.inventory.tokenizer)?.append("abc", &mut ids);
    assert_eq!(ids, [97, 257]);
    let e = Encoder::for_model(&pack.spec, &pack.inventory.tokenizer)?;
    let mut q: Request =
        serde_json::from_value(json!({"messages":[{"role":"user","content":"abc"}]}))?;
    let prompt = e.encode(&mut q)?;
    assert!(!prompt.thinking && e.dialect().terminal(511) && !e.dialect().terminal(510));
    assert!(prompt.ids.windows(2).any(|p| p == [97, 257]));
    let model = DenseModel::load(source)?;
    // No direct file, mapped address or sidecar. The same model loader
    // must be able to operate on a logical tensor address space.
    struct Bytes<'a>(&'a Pack, std::sync::Arc<[u8]>);
    struct Stream(std::io::Cursor<std::sync::Arc<[u8]>>);
    impl std::io::Read for Stream {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(out)
        }
    }
    impl std::io::Seek for Stream {
        fn seek(&mut self, p: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(p)
        }
    }
    impl spud_reference::WeightReader for Stream {}
    impl WeightSource for Bytes<'_> {
        fn inventory(&self) -> &spud_format::Inventory {
            &self.0.inventory
        }
        fn spec(&self) -> &spud_format::ModelSpec {
            &self.0.spec
        }
        fn reader(&self) -> Result<Box<dyn spud_reference::WeightReader>> {
            Ok(Box::new(Stream(std::io::Cursor::new(self.1.clone()))))
        }
    }
    let ram = Bytes(&pack, std::fs::read(&path)?.into());
    let alternative = DenseModel::load(&ram)?;
    let mut reference = alternative.state(128)?;
    let mut state = model.state(128)?;
    for &token in &prompt.ids {
        state.step(token, false)?;
        reference.step(token, false)?;
    }
    let values = state.step(257, true)?;
    assert_eq!(values.len(), 512);
    assert_eq!(values, reference.step(257, true)?);
    assert_eq!(values.iter().position(|&x| x > 0.), Some(b'x' as usize));
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_spud"))
        .args(["plan", "--model"])
        .arg(&path)
        .args([
            "--simulate-gpu-mib",
            "16384",
            "--simulate-host-mib",
            "65536",
            "--simulate-shared-mib",
            "32768",
            "--audit-memory",
            "--explain",
            "--json",
            "--ctx",
            "128",
        ])
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout)?;
    assert_eq!(report["audit"]["matches"], true);
    assert_eq!(
        report["explanation"]["pack"]["spudple_length"],
        "not_required"
    );
    assert_eq!(
        report["explanation"]["kernels"]["decoder"]["status"],
        "reference_only"
    );
    assert_eq!(report["placement"]["overhead"]["ple"], 0);
    assert_eq!(
        report["placement"]["weights"]["vram"],
        report["total_weights"]
    );
    drop(pack);
    use std::io::{Seek, SeekFrom, Write};
    let mut file = std::fs::OpenOptions::new().write(true).open(&path)?;
    file.seek(SeekFrom::Start(4096))?;
    file.write_all(&[123])?;
    drop(file);
    assert!(Pack::open(&path, true).is_err());
    Ok(())
}

// The parser leaves this pair to the planner, whatever the model family.
#[test]
fn every_plan_rejects_a_loan_with_short_cpu_tiles() -> Result<()> {
    let root = common::Fixture::new()?;
    let path = root.0.join("dense.spud");
    common::write_model(&path, b'x')?;
    for (loan, ok) in [("--prefill-loan", false), ("--prefill-loan=false", true)] {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_spud"))
            .args(["plan", "--model"])
            .arg(&path)
            .args(["--simulate-gpu-mib", "16384", "--simulate-host-mib"])
            .args(["65536", "--simulate-shared-mib", "32768", "--ctx", "128"])
            .args(["--stream-experts", "--cpu-short-tiles", loan, "--json"])
            .output()?;
        let error = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.success(), ok, "{loan}: {error}");
        assert!(ok || error.contains("cannot be used with --cpu-short-tiles"));
        // The conflict comes before any model access.
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_spud"))
            .args(["plan", "--model", "absent.spud", "--stream-experts"])
            .args(["--cpu-short-tiles", loan, "--json", "--explain"])
            .output()?;
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success());
        assert_eq!(
            !error.contains("cannot be used with"),
            ok,
            "{loan}: {error}"
        );
        assert_eq!(result.stdout.is_empty(), !ok);
    }
    Ok(())
}
