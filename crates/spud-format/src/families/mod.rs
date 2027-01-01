use crate::{
    Manifest,
    graph::{Features, Role, Spec},
    spec::*,
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
pub mod dense;
pub mod muse;
pub mod nemochonk;
pub mod qwen4;
pub mod transformer;
pub trait FamilySchema: Sync {
    fn resolve(&self, manifest: &Manifest) -> Result<ModelSpec>;
    fn tensors(&self, spec: &ModelSpec) -> Result<BTreeMap<String, Spec>>;
}
pub fn schema(id: &str) -> Result<&'static dyn FamilySchema> {
    match id {
        crate::graph::MODEL => Ok(&qwen4::Qwen4),
        muse::ID => Ok(&transformer::Transformer),
        nemochonk::ID => Ok(&nemochonk::NemoChonk),
        dense::ID => Ok(&dense::DenseGqa),
        _ => anyhow::bail!("unknown graph {id}"),
    }
}

#[test]
fn retired_text_graph_cannot_be_opened() {
    assert!(schema("gemma4-text").is_err());
}
