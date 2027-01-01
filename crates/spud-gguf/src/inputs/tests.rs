use super::*;
use spud_format::graph::{TABLE, graph};
use spud_format::layout::Encoding;

fn fixture() -> Inputs {
    Inputs {
        model: "fixture.gguf".into(),
        shard: Vec::new(),
        ple: None,
        mtp: None,
        mmproj: None,
    }
}

#[test]
fn unreadable_metadata_does_not_claim_a_family_or_resources() {
    let mut checks = Inspection::default();
    let err = gguf::read(&b"BAD!"[..], 4, |meta| {
        select_importer(meta, &fixture(), &mut checks).map(|_| ())
    })
    .unwrap_err();
    let report = crate::inspection_report(&checks, Some(&err));
    assert_eq!(report["schema"], 1);
    assert!(report["architecture"].is_null() && report["resources"].is_null());
    let checks = &report["compatibility"];
    assert_eq!(checks["metadata_readable"], false);
    assert_eq!(checks["graph_validated"], false);
    assert_eq!(checks["convertible"], false);
    assert!(checks["reason"].as_str().unwrap().contains("magic"));
}

#[test]
fn unsupported_metadata_reports_the_family_before_tensor_parsing() {
    // Declare a tensor but deliberately omit its directory and payload.
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    let key = "general.architecture";
    data.extend((key.len() as u64).to_le_bytes());
    data.extend(key.as_bytes());
    data.extend(8u32.to_le_bytes());
    for arch in ["unknown-test", "gemma4", "qwen4exp"] {
        let mut checks = Inspection::default();
        let mut bytes = data.clone();
        bytes.extend((arch.len() as u64).to_le_bytes());
        bytes.extend(arch.as_bytes());
        let err = gguf::read(&bytes[..], bytes.len() as u64, |meta| {
            select_importer(meta, &fixture(), &mut checks).map(|_| ())
        })
        .context("reading test file")
        .unwrap_err();
        let report = crate::inspection_report(&checks, Some(&err));
        assert_eq!(report["architecture"], arch);
        let status = &report["compatibility"];
        assert_eq!(status["metadata_readable"], true);
        for key in [
            "graph_validated",
            "convertible",
            "payloads_verified",
            "runtime_verified",
        ] {
            assert_eq!(status[key], false);
        }
        let reason = status["reason"].as_str().unwrap();
        if arch == "qwen4exp" {
            assert_eq!(report["resources"]["ple"]["required"], true);
            assert_eq!(report["resources"]["ple"]["source"], "unchecked");
            assert!(reason.contains("truncated"));
        } else {
            assert!(report["resources"].is_null());
            assert!(reason.contains(arch) && reason.contains("no importer"));
        }
    }
}

#[test]
fn long_architecture_is_bounded_in_json_and_stderr_without_matching_a_prefix() {
    let prefix = format!("{}{}", model::ARCHITECTURE, "中".repeat(120));
    assert_eq!(prefix.chars().count(), 128);
    for (name, truncated) in [
        (prefix.clone(), false),
        (format!("{prefix}{}", "\n\\\"".repeat(4096)), true),
        (format!("{}END", "\0\\\"".repeat(4096)), true),
    ] {
        let meta = Metadata::from([("general.architecture".into(), name.clone().into())]);
        let mut checks = Inspection::default();
        let err = select_importer(&meta, &fixture(), &mut checks).unwrap_err();
        assert!(err.is::<UnsupportedArchitecture>());
        assert!(err.to_string().len() < 2048);
        let report = crate::inspection_report(&checks, Some(&err));
        assert!(report.to_string().len() < 4096);
        assert_eq!(report["compatibility"]["convertible"], false);
        if truncated {
            assert_eq!(report["architecture_truncated"], true);
            assert!(
                report["architecture"]
                    .as_str()
                    .unwrap()
                    .ends_with("… [truncated]")
            );
        } else {
            assert!(report.get("architecture_truncated").is_none());
            assert_eq!(report["architecture"], name);
        }
    }
}

#[test]
fn only_the_root_shard_selects_the_importer_and_v1_still_checks_metadata() {
    let args = fixture();
    let mut checks = Inspection::default();
    let mut meta = Metadata::from([("split.no".into(), 1.into())]);
    assert!(
        select_importer(&meta, &args, &mut checks)
            .unwrap()
            .is_none()
    );
    assert!(!checks.metadata_readable);
    meta.insert("split.no".into(), 0.into());
    let err = select_importer(&meta, &args, &mut checks).unwrap_err();
    let report = crate::inspection_report(&checks, Some(&err));
    assert!(report["architecture"].is_null() && report["resources"].is_null());
    assert_eq!(report["compatibility"]["metadata_readable"], true);
    assert_eq!(report["compatibility"]["convertible"], false);
    meta.insert("general.architecture".into(), "qwen4exp".into());
    let import = select_importer(&meta, &args, &mut checks).unwrap().unwrap();
    let mut root = part(0, "tensor");
    root.dir.meta = meta;
    root.split.count = 1;
    root.split.total = 1;
    let err = import(BTreeMap::from([(0, root)]), args, &mut checks, false)
        .err()
        .unwrap();
    assert!(err.to_string().contains("RMS normalization epsilon"));
    let report = crate::inspection_report(&checks, Some(&err));
    assert_eq!(report["compatibility"]["graph_validated"], false);
    assert_eq!(report["resources"]["ple"]["source"], "missing");
    for key in ["mtp", "mmproj"] {
        assert_eq!(report["resources"][key]["required"], false);
        assert_eq!(report["resources"][key]["source"], "absent");
    }
}

fn part(index: u64, name: &str) -> Part {
    let entry = Entry {
        name: name.into(),
        encoding: Encoding::F32,
        dims: vec![2],
        offset: 128,
        bytes: 8,
    };
    Part {
        file: File::open(std::env::current_exe().unwrap()).unwrap(),
        dir: Directory {
            version: 3,
            data_start: 128,
            file_bytes: 136,
            meta: Metadata::new(),
            entries: vec![entry],
        },
        split: Split {
            index,
            count: 3,
            total: 3,
        },
    }
}

#[test]
fn three_shards_require_unique_names_and_complete_indices() {
    let validate_parts =
        |parts: &BTreeMap<u64, Part>, has_ple| qwen4::validate_parts(&inventory(parts)?, has_ple);
    let mut parts = BTreeMap::from([(2, part(2, TABLE)), (0, part(0, "a")), (1, part(1, "b"))]);
    assert!(validate_parts(&parts, false).is_ok());
    parts.insert(1, part(1, "a"));
    assert!(validate_parts(&parts, true).is_err());
    parts.remove(&1);
    assert!(validate_parts(&parts, true).is_err()); // an external PLE cannot fill a non-PLE hole
    parts.remove(&2);
    assert!(validate_parts(&parts, true).is_err());
    parts.insert(1, part(1, "b"));
    assert!(validate_parts(&parts, false).is_err());
    assert!(validate_parts(&parts, true).is_ok());
    parts.remove(&0);
    assert!(validate_parts(&parts, true).is_err());
}

#[test]
fn validates_single_and_split_metadata() {
    let mut meta = Metadata::new();
    let one = split(&meta, 17).unwrap();
    assert_eq!((one.index, one.count, one.total), (0, 1, 17));
    meta.insert("split.count".into(), 3.into());
    assert!(split(&meta, 1).is_err());
    meta.insert("split.no".into(), 1.into());
    meta.insert("split.tensors.count".into(), 3.into());
    assert!(split(&meta, 1).is_ok());
    meta.insert("split.no".into(), 3.into());
    assert!(split(&meta, 1).is_err());
}

fn graph_entries(specs: &BTreeMap<String, Spec>) -> Vec<Entry> {
    specs
        .iter()
        .map(|(name, spec)| Entry {
            name: name.clone(),
            dims: spec.dims.clone(),
            encoding: Encoding::F32,
            offset: 0,
            bytes: Encoding::F32.bytes(&spec.dims).unwrap(),
        })
        .collect()
}

#[test]
fn reports_embedded_and_external_roles() {
    let features = Features {
        mtp: true,
        vision: true,
    };
    let specs = graph(features);
    let entries = graph_entries(&specs);
    let names = entries.iter().map(|t| t.name.as_str()).collect();
    let base = Inventory {
        names,
        missing: vec![],
        total: entries.len() as u64,
    };
    let mut args = fixture();
    let resources = qwen4::resources(&args, Some(&base));
    args.ple = Some("ple.gguf_file".into());
    args.mtp = Some("mtp.gguf".into());
    args.mmproj = Some("mmproj.gguf".into());
    let overrides = qwen4::resources(&args, Some(&base));
    for key in ["ple", "mtp", "mmproj"] {
        assert_eq!(resources[key]["source"], "embedded");
        assert_eq!(overrides[key]["source"], "external");
        assert_eq!(overrides[key]["required"], key == "ple");
    }
    validate_group(entries.iter(), &specs, None).unwrap();
}

#[test]
fn overrides_must_have_complete_roles_and_exact_axes() {
    let specs = graph(Features {
        mtp: true,
        vision: true,
    });
    let mut entries = graph_entries(&specs);
    assert_eq!(entries.len(), 1246);
    assert!(validate_group(entries.iter(), &specs, None).is_ok());
    let mut mtp: Vec<_> = entries
        .iter()
        .filter(|t| t.name.starts_with("blk.40."))
        .cloned()
        .collect();
    assert!(validate_group(mtp.iter(), &specs, Some(Role::Mtp)).is_ok());
    mtp.pop();
    assert!(validate_group(mtp.iter(), &specs, Some(Role::Mtp)).is_err());
    let table = entries.iter_mut().find(|t| t.name == TABLE).unwrap();
    assert!(validate_group(std::iter::once(&*table), &specs, Some(Role::Ple)).is_ok());
    table.dims.reverse();
    assert!(validate_group(std::iter::once(&*table), &specs, Some(Role::Ple)).is_err());
    entries.retain(|t| t.name != "output.weight");
    let mut expected = specs;
    expected.remove(TABLE);
    entries.retain(|t| t.name != TABLE);
    assert!(
        validate_group(entries.iter(), &expected, None)
            .unwrap_err()
            .to_string()
            .contains("output.weight")
    );
}

#[test]
fn direct_shard_rules_follow_the_model_family() {
    // One main GGUF with two tensors, plus one absent PLE-only shard.
    let make = || {
        let mut root = part(0, "a");
        root.split.count = 2;
        root.dir.entries.extend(part(0, "b").dir.entries);
        BTreeMap::from([(0, root)])
    };
    let parts = make();
    let base = inventory(&parts).unwrap();
    assert!(qwen4::validate_parts(&base, true).is_ok());
    assert!(qwen4::validate_parts(&base, false).is_err());
    for assemble in [transformer::assemble as Importer, nemochonk::assemble] {
        let error = assemble(make(), fixture(), &mut Inspection::default(), true)
            .err()
            .expect("incomplete non-Qwen4 model accepted");
        assert!(error.to_string().contains("missing shard"));
    }
    let mut parts = make();
    parts.get_mut(&0).unwrap().dir.entries[0].name = TABLE.into();
    assert!(qwen4::validate_parts(&inventory(&parts).unwrap(), true).is_err());
    parts.get_mut(&0).unwrap().dir.entries.clear();
    assert!(qwen4::validate_parts(&inventory(&parts).unwrap(), true).is_err());
}

#[test]
fn rejects_inconsistent_shard_metadata() {
    let mut a = part(0, "a");
    let mut b = part(1, "b");
    a.dir
        .meta
        .insert("general.architecture".into(), "qwen4exp".into());
    b.dir
        .meta
        .insert("general.architecture".into(), "other".into());
    let parts = BTreeMap::from([(0, a), (1, b), (2, part(2, TABLE))]);
    assert!(
        directory::complete(&parts)
            .unwrap_err()
            .to_string()
            .contains("inconsistent metadata")
    );
}
