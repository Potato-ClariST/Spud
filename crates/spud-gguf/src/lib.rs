//! Checked GGUF directories, source selection and graph validation.
//! No GPU dependency, conversion, or path-based reopening of selected inputs.
pub mod gguf;
pub mod inputs;
mod model;
use inputs::Inspection;
use serde_json::{Value, json};

pub fn inspection_report(checks: &Inspection, error: Option<&anyhow::Error>) -> Value {
    let mut report = json!({
        "schema": 1,
        "architecture": checks.architecture,
        "resources": checks.resources,
        "compatibility": {
            "metadata_readable": checks.metadata_readable,
            "graph_validated": checks.graph_validated,
            "convertible": checks.convertible,
            "payloads_verified": false,
            "runtime_verified": false,
            "execution": "unchecked",
            "performance": "unmeasured"
        }
    });
    if let Some(err) = error {
        let reason = match err.downcast_ref::<inputs::UnsupportedArchitecture>() {
            Some(source) => source.to_string(),
            None => format!("{err:#}"),
        };
        report["compatibility"]["reason"] = reason.into();
    }
    if checks.architecture_truncated {
        report["architecture_truncated"] = true.into();
    }
    if let Some(directory) = &checks.directory {
        report["directory"] = directory.clone();
    }
    report
}

/// The legacy .spudple has no header. Both released Qwen4 Q8_0 packs
/// carry these same SHA-256 values. A standalone build writes its own
/// portable receipt alongside the pages.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct PleDigests {
    pub source: String,
    pub tensor: String,
    pub pages: String,
}
impl PleDigests {
    pub fn read(path: &std::path::Path) -> anyhow::Result<Self> {
        use std::io::Read;
        let receipt = path.with_extension("spudple.json");
        match inputs::open_read(&receipt) {
            Ok(f) => {
                anyhow::ensure!(f.metadata()?.len() <= 1024, "oversized PLE receipt");
                let proof: Self = serde_json::from_reader(f.take(1025))?;
                for d in [&proof.source, &proof.tensor, &proof.pages] {
                    anyhow::ensure!(
                        d.len() == 64
                            && d.bytes()
                                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                        "invalid PLE checksum"
                    );
                }
                Ok(proof)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                source: "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec".into(),
                tensor: "3d2a20b504be4f7fe9369e7b22da6a1634496acac504553609aeea327a0d9fa7".into(),
                pages: "cfe8606d9e7874d232df398d2bd87fafbaca86546e1f87b4c962e0e6393f6b9b".into(),
            }),
            Err(e) => Err(e.into()),
        }
    }
}
