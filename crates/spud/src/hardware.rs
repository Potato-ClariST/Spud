//! Live Windows capability checks and the stable subset used for tuning.
use crate::{hip, resident};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use spud_reference::Model;
use std::{ffi::c_void, fs::File, os::windows::io::AsRawHandle, path::PathBuf};

#[repr(C)]
struct Storage {
    volume: u64,
    logical: u32,
    physical: u32,
    bus: u32,
    queueing: u32,
    product: [u8; 128],
    revision: [u8; 64],
    serial: [u8; 256],
}

unsafe extern "C" {
    fn spud_storage(file: *mut c_void, out: *mut Storage) -> u32;
    fn spud_physical_cores() -> u32;
}

pub fn cores() -> (u64, u64) {
    let logical = std::thread::available_parallelism().map_or(1, usize::from) as u64;
    let physical = match unsafe { spud_physical_cores() } {
        0 => logical.div_ceil(2),
        n => logical.min(u64::from(n)),
    };
    (logical, physical)
}

fn compatible_sectors(logical: u32, physical: u32) -> bool {
    logical != 0 && 4096u32.is_multiple_of(logical) && physical <= 4096
}

fn storage(file: &File) -> Result<Value> {
    // Zero-fill optional descriptor strings. Keep raw serials local.
    let mut raw: Storage = unsafe { std::mem::zeroed() };
    let code = unsafe { spud_storage(file.as_raw_handle(), &mut raw) };
    if code != 0 {
        return Err(std::io::Error::from_raw_os_error(code as i32).into());
    }
    let mut id = Sha256::new();
    id.update(raw.volume.to_le_bytes());
    id.update(raw.serial);
    let text = |a: &[u8]| {
        String::from_utf8_lossy(a)
            .trim_end_matches(char::from(0))
            .trim()
            .to_owned()
    };
    let bus = match raw.bus {
        7 => "USB",
        11 => "SATA",
        16 => "Storage Spaces",
        17 => "NVMe",
        0 => "unknown",
        _ => "other",
    };
    Ok(
        json!({"identity":hex::encode(id.finalize()), "logical_sector":raw.logical,
        "physical_sector":raw.physical, "bus":bus,"bus_type":raw.bus,"command_queueing":match raw.queueing {1=>Some(false),2=>Some(true),_=>None},"model":text(&raw.product),
        "firmware":text(&raw.revision),"page_io":compatible_sectors(raw.logical,raw.physical)}),
    )
}

fn cpu() -> Value {
    let (logical, physical) = cores();
    let mut brand = Vec::new();
    let cpuid = std::arch::x86_64::__cpuid;
    if cpuid(0x80000000).eax >= 0x80000004 {
        for id in 0x80000002..=0x80000004 {
            let row = cpuid(id);
            for word in [row.eax, row.ebx, row.ecx, row.edx] {
                brand.extend(word.to_le_bytes())
            }
        }
    }
    json!({"brand":String::from_utf8_lossy(&brand).trim_matches(char::from(0)).trim(),
        "logical":logical,"physical":physical,"avx2":is_x86_feature_detected!("avx2"),
        "fma":is_x86_feature_detected!("fma"),"f16c":is_x86_feature_detected!("f16c"),
        "q8_k_activations":resident::simd()})
}

// Exclude utilization, free memory, process counters, paths and boot-local LUID.
pub fn identity(
    r: &hip::Readings,
    pack: Option<&dyn spud_reference::WeightSource>,
) -> Result<Value> {
    let mut info = json!({"gpu":{"name":r.name,"arch":r.arch,"wave":r.wave,
        "device_id":r.device_id,"revision":r.revision,"hip_multiprocessors":r.compute_units,
        "mapped_host":r.mapped_host,"max_threads_per_block":r.max_threads,
        "runtime":r.runtime,"hip_driver":r.driver,"display_driver":r.display_driver,
        "vram":r.hip_total},"cpu":cpu(),"ram":r.host_total});
    if let Some(pack) = pack
        && let Some((main, side)) = pack.storage()?
    {
        info["storage"] = json!({"main":storage(&main).context("probing model storage")?,
            "ple":side.as_ref().map(storage).transpose().context("probing PLE storage")?});
    }
    Ok(info)
}

pub fn check(info: &Value, mapped: bool, q8: bool) -> Result<()> {
    ensure!(
        info["storage"]["ple"]["page_io"] == true,
        "PLE storage cannot serve unbuffered 4096-byte pages"
    );
    ensure!(
        !mapped || info["gpu"]["mapped_host"] == true,
        "device routing requires mapped host memory"
    );
    ensure!(
        !q8 || info["cpu"]["q8_k_activations"] == true,
        "Q8_K activations need AVX2, FMA and F16C"
    );
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    Qwen4,
    Dense,
    Nano,
    Reference,
}

impl Backend {
    fn hardware(self, info: &Value) -> Result<()> {
        match self {
            Self::Qwen4 => check(info, true, true),
            Self::Dense | Self::Nano | Self::Reference => Ok(()),
        }
    }
}

pub fn run(model: Option<PathBuf>, ple: Option<PathBuf>, compact: bool) -> Result<()> {
    let pack = model
        .map(|p| Model::open_with_ple(&p, ple.as_deref(), false))
        .transpose()?;
    let readings = hip::probe()?;
    let device = hip::validate_device(&readings.arch, readings.wave, readings.max_threads);
    let info = identity(
        &readings,
        pack.as_ref()
            .map(|p| p as &dyn spud_reference::WeightSource),
    )?;
    let mut report = json!({"schema":1,"hardware":info,"live":readings,
        "device_supported":device.is_ok(), "device_error":device.as_ref().err().map(ToString::to_string),
        "execution":"untested","performance":"unmeasured"});
    report["hip_source"] = json!(if hip::PORTABLE {
        "windows-driver"
    } else {
        "sdk"
    });
    report["hip_build_version"] = json!(hip::build_hip_version());
    if let Some(p) = pack.as_ref() {
        let (backend, decoder) = if p.spec.is_qwen4() {
            (Backend::Qwen4, resident::check_decoder(p, true, true))
        } else if p.spec.is_nemochonk() {
            (Backend::Nano, crate::plan::tiers::check_nemochonk(p))
        } else if p.spec.dense_rules.is_some() {
            (Backend::Dense, crate::plan::tiers::check_dense(p))
        } else {
            (Backend::Reference, Ok(()))
        };
        let mtp =
            (backend == Backend::Qwen4 && p.spec.mtp.is_some()).then(|| resident::check_mtp(p));
        let hardware = backend.hardware(&info);
        let ready = decoder.is_ok() && hardware.is_ok() && device.is_ok();
        let mut encodings = std::collections::BTreeMap::new();
        for t in &p.inventory.tensors {
            *encodings.entry(t.encoding).or_insert(0usize) += 1;
        }
        let issues = [
            device.as_ref().err(),
            hardware.as_ref().err(),
            decoder.as_ref().err(),
            mtp.as_ref().and_then(|m| m.as_ref().err()),
        ]
        .into_iter()
        .flatten()
        .map(|e| format!("{e:#}"))
        .collect::<Vec<_>>();
        report["pack"] = json!({"encodings":encodings,"ple":p.ple_encoding(),"features":p.inventory.features,
            "payloads_verified":false,"vision_supported":resident::vision_supported(p),
            "rdna4_device_routing":backend == Backend::Qwen4 && ready,
            "dense_hip":backend == Backend::Dense && ready,
            "nemochonk_hip":backend == Backend::Nano && ready,
            "mtp":mtp.is_some_and(|m|m.is_ok()),"memory_fit":"use spud plan",
            "issues":issues});
    }
    if compact {
        println!("{report}")
    } else {
        println!("{}", serde_json::to_string_pretty(&report)?)
    }
    Ok(())
}

#[cfg(test)]
mod tests;
