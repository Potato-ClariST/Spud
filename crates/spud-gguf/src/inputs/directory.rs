//! Family-independent inspection of main GGUF shards. No role guesses or
//! auxiliary files. Directory completeness says nothing about graph support.
use super::*;
use serde_json::{Value, json};

pub(super) fn complete(parts: &BTreeMap<u64, Part>) -> Result<()> {
    let base = inventory(parts)?;
    ensure!(
        base.missing.is_empty(),
        "missing shard indices {:?}",
        base.missing
    );
    ensure!(
        base.names.len() as u64 == base.total,
        "found {} tensors, split.tensors.count declares {}",
        base.names.len(),
        base.total,
    );
    Ok(())
}

pub(super) fn report(parts: &BTreeMap<u64, Part>, read: Result<()>) -> Value {
    let first = parts.values().next();
    let mut encodings = BTreeMap::new();
    let mut count = 0usize;
    let mut bytes = Some(0u64);
    for entry in parts.values().flat_map(|p| &p.dir.entries) {
        *encodings.entry(entry.encoding).or_insert(0usize) += 1;
        count += 1;
        bytes = bytes.and_then(|n| n.checked_add(entry.bytes));
    }
    let status = read
        .and_then(|_| complete(parts))
        .and_then(|_| bytes.context("combined tensor byte count overflow"));
    let shards: Vec<_> = parts
        .values()
        .map(|part| {
            let d = &part.dir;
            let mut shard = json!({
                "index":part.split.index, "version":d.version, "file_bytes":d.file_bytes,
                "data_start":d.data_start, "tensor_count":d.entries.len(),
                "tensor_end_exclusive":d.entries.last().map(|t| t.offset + t.bytes),
            });
            // Only a complete set has a bounded, unambiguous tensor inventory.
            if status.is_ok() {
                shard["tensors"] = json!(d.entries);
            }
            shard
        })
        .collect();
    let mut report = json!({
        "scope":"main_gguf", "valid":status.is_ok(),
        "declared_shards":first.map(|p| p.split.count),
        "declared_tensors":first.map(|p| p.split.total),
        "shards":shards, "tensor_count":count, "tensor_bytes":bytes, "encodings":encodings,
    });
    if let Err(error) = status {
        // Counts and ranges cover only the directories successfully read.
        report["error"] = error.root_cause().to_string().into();
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A directory that one test owns, removed on drop.
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Result<Self> {
            // Parallel tests can observe the same clock tick, so the time
            // alone is not a unique name.
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "spud-directory-{}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_nanos()
            ));
            std::fs::create_dir(&dir)?;
            Ok(Self(dir))
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn shard(path: &Path, index: u32, name: &str, short: bool) -> Result<()> {
        let string = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend((4u64 - u64::from(index)).to_le_bytes());
        for (k, v) in [
            ("split.count", 2),
            ("split.no", index),
            ("split.tensors.count", 2),
        ] {
            string(&mut b, k);
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        if index == 0 {
            string(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            string(&mut b, "unknown-test");
        }
        string(&mut b, name);
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend((8 * index).to_le_bytes()); // F32 or Q8_0
        b.extend(32u64.to_le_bytes()); // padding before first tensor
        let bytes = if index == 0 { 128 } else { 34 };
        let mut file = File::create_new(path)?;
        file.write_all(&b)?;
        file.set_len((b.len() as u64).next_multiple_of(32) + 32 + bytes - u64::from(short))?;
        Ok(())
    }

    fn rejected(second: Option<&str>, short: bool, json: bool) -> Result<Value> {
        let dir = Fixture::new()?;
        let file = |index| dir.0.join(format!("spud-{index:05}-of-00002.gguf"));
        let (root, tail) = (file(1), file(2));
        shard(&root, 0, "a", false)?;
        if let Some(name) = second {
            shard(&tail, 1, name, short)?;
        }
        let args = Inputs {
            // A valid non-root selection must still find the metadata shard.
            model: if json && !short && second.is_some() {
                tail.clone()
            } else {
                root.clone()
            },
            shard: vec![],
            ple: Some(root.with_extension("absent")),
            mtp: None,
            mmproj: None,
        };
        let mut checks = Inspection::default();
        let err = resolve(args, &mut checks, json)
            .err()
            .expect("unknown family accepted");
        assert!(err.is::<UnsupportedArchitecture>());
        let report = crate::inspection_report(&checks, Some(&err));
        assert_eq!(report["architecture"], "unknown-test");
        assert!(report["resources"].is_null());
        let compatibility = &report["compatibility"];
        assert_eq!(compatibility["metadata_readable"], true);
        assert_eq!(compatibility["graph_validated"], false);
        assert_eq!(compatibility["convertible"], false);
        assert_eq!(compatibility["payloads_verified"], false);
        assert!(
            compatibility["reason"]
                .as_str()
                .unwrap()
                .contains("no importer")
        );
        Ok(report)
    }

    #[test]
    fn unknown_family_keeps_the_main_shards_without_assigning_roles() -> Result<()> {
        let report = rejected(Some("b"), false, true)?;
        let d = &report["directory"];
        assert_eq!(d["valid"], true);
        assert_eq!(d["declared_shards"], 2);
        assert_eq!(d["tensor_count"], 2);
        assert_eq!(d["tensor_bytes"], 162);
        assert_eq!(d["encodings"], json!({"F32":1,"Q8_0":1}));
        for (index, shard) in d["shards"].as_array().unwrap().iter().enumerate() {
            let t = &shard["tensors"][0];
            assert_eq!(shard["index"], index);
            assert_eq!(shard["tensor_end_exclusive"], shard["file_bytes"]);
            assert_eq!(t["offset"], shard["data_start"].as_u64().unwrap() + 32);
            assert_eq!(t["dims"], json!([32]));
            assert!(t.get("role").is_none());
        }
        Ok(())
    }

    #[test]
    fn bad_directories_do_not_mask_the_importer_error() -> Result<()> {
        for (second, short, reason) in [
            (Some("a"), false, "duplicate tensor"),
            (Some("b"), true, "beyond file length"),
            (None, false, "missing shard"),
        ] {
            let report = rejected(second, short, true)?;
            let d = &report["directory"];
            assert_eq!(d["valid"], false);
            assert!(d["error"].as_str().unwrap().contains(reason));
            assert!(d["shards"][0].get("tensors").is_none());
        }
        // The conversion and text modes still stop at the root metadata.
        assert!(rejected(Some("b"), true, false)?.get("directory").is_none());
        Ok(())
    }
}
