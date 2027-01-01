use super::*;
use spud_format::{
    graph::{Features, PleHash, graph},
    layout::Encoding,
};
use spud_gguf::{
    gguf::Entry,
    inputs::{Config, Source},
};

#[test]
fn directory_report_separates_conversion_from_execution() {
    let features = Features {
        mtp: true,
        vision: true,
    };
    let specs = graph(features);
    let entries = specs
        .iter()
        .map(|(name, spec)| Entry {
            name: name.clone(),
            dims: spec.dims.clone(),
            encoding: Encoding::F32,
            offset: 0,
            bytes: Encoding::F32.bytes(&spec.dims).unwrap(),
        })
        .collect();
    let config = Config {
        architecture: "qwen4exp",
        mtp: true,
        tokenizer: Default::default(),
        ple: Some(PleHash {
            multipliers: [3, 5, 7],
            offsets: std::array::from_fn(|i| i as u64 * 10_000_223),
            sizes: [10_000_223; 16],
        }),
    };
    // Only the directory is exercised. No checkpoint or HIP device is needed.
    let sources = vec![Source {
        label: "model-0".into(),
        file: File::open(std::env::current_exe().unwrap()).unwrap(),
        entries,
    }];
    let plan = Plan {
        signature: spud_format::graph_signature(features, config.ple.as_ref().unwrap()).unwrap(),
        spec: spud_format::families::qwen4::spec(features),
        sources,
        config,
        features,
        specs,
    };
    let mut checks = Inspection {
        metadata_readable: true,
        architecture: Some("qwen4exp".into()),
        graph_validated: true,

        ..Inspection::default()
    };
    let report = crate::inspect(plan, true, None, &mut checks)
        .unwrap()
        .unwrap();
    let status = &report["compatibility"];
    assert_eq!(status["graph_validated"], true);
    assert_eq!(status["convertible"], true);
    assert_eq!(status["native_hip"]["rdna4"]["supported"], false);
    assert_eq!(status["payloads_verified"], false);
    assert_eq!(status["runtime_verified"], false);
    assert_eq!(status["execution"], "unchecked");
    assert_eq!(status["performance"], "unmeasured");
    assert_eq!(report["tensor_count"], 1246);
    assert_eq!(report["tensors"].as_array().unwrap().len(), 1246);
    assert!(report["tensor_bytes"].as_u64().unwrap() > 0);
}
