//! Runtime tensor inventory. Main offsets live in a source-defined address
//! space. Only the v2 envelope requires canonical 4 KiB page placement.
use super::*;

#[derive(Debug)]
pub struct Inventory {
    pub model: String,
    pub features: Features,
    pub required: Vec<String>,
    pub graph_sha256: String,
    pub sources: Vec<Source>,
    pub ple: Option<PleHash>,
    pub ple_sha256: String,
    pub tokenizer: Assets,
    pub tensors: Vec<Tensor>,
}

impl From<Manifest> for Inventory {
    fn from(m: Manifest) -> Self {
        Self {
            model: m.model,
            features: m.features,
            required: m.required,
            graph_sha256: m.graph_sha256,
            sources: m.sources,
            ple: m.ple,
            ple_sha256: m.ple_sha256,
            tokenizer: m.tokenizer,
            tensors: m.tensors,
        }
    }
}

impl Inventory {
    pub fn validate_tensors(spec: &ModelSpec, tensors: &[Tensor]) -> Result<()> {
        let mut specs = families::schema(&spec.family_id)?.tensors(spec)?;
        for t in tensors {
            let spec = specs
                .remove(&t.name)
                .with_context(|| format!("duplicate or unknown tensor {}", t.name))?;
            ensure!(
                spec.role == t.role && spec.dims == t.dims,
                "wrong tensor role or dimensions for {}",
                t.name
            );
            let ple = t.role == Role::Ple;
            ensure!(
                t.layout == Layout::for_tensor(t.encoding, ple)
                    && t.stored_bytes == t.layout.stored_bytes(t.encoding, &t.dims)?,
                "invalid layout or size for {}",
                t.name
            );
        }
        ensure!(
            specs.is_empty(),
            "incomplete graph, missing {:?}",
            specs.keys().next()
        );
        Ok(())
    }
}
