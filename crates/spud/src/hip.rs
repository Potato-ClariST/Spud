use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use spud_format::layout::Encoding;
use spud_reference::Gemv;
use std::{
    env,
    ffi::{CStr, c_void},
    os::windows::ffi::OsStrExt,
    path::PathBuf,
    ptr::null_mut,
};

#[repr(C)]
struct Raw {
    name: [u8; 256],
    arch: [u8; 256],
    wave: i32,
    runtime: i32,
    driver: i32,
    compute_units: i32,
    mapped_host: i32,
    max_threads: i32,
    device_id: u32,
    revision: u32,
    display_driver: u64,
    hip_free: u64,
    hip_total: u64,
    dxgi_budget: u64,
    dxgi_used: u64,
    dxgi_shared_budget: u64,
    dxgi_shared_used: u64,
    host_free: u64,
    host_total: u64,
    working_set: u64,
    peak_working_set: u64,
    private_bytes: u64,
    peak_commit: u64,
}
#[derive(Serialize, Clone)]
pub struct Readings {
    pub name: String,
    pub arch: String,
    pub wave: i32,
    pub runtime: i32,
    pub driver: i32,
    pub compute_units: i32,
    pub mapped_host: bool,
    pub max_threads: i32,
    pub device_id: u32,
    pub revision: u32,
    pub display_driver: String,
    pub hip_free: u64,
    pub hip_total: u64,
    pub dxgi_budget: u64,
    pub dxgi_used: u64,
    pub dxgi_shared_budget: u64,
    pub dxgi_shared_used: u64,
    pub host_free: u64,
    pub host_total: u64,
    pub working_set: u64,
    pub peak_working_set: u64,
    pub private_bytes: u64,
    pub peak_commit: u64,
}
#[repr(C)]
pub struct Device {
    // Mirrors Buffers in runtime.cpp. Null is valid for partial initialization.
    handles: [*mut c_void; 9],
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
}
unsafe extern "C" {
    fn spud_build_hip_version() -> i32;
    fn hipRuntimeGetVersion(version: *mut i32) -> i32;
    fn hipGetDeviceCount(count: *mut i32) -> i32;
    fn spud_device_info(ordinal: i32, raw: *mut Raw) -> i32;
    fn spud_readings(raw: *mut Raw, requested: i32) -> i32;
    fn spud_open(
        b: *mut Device,
        image: *const u8,
        vision: *const u8,
        mmq: *const u8,
        dense: *const u8,
        quants: *const u8,
        streaming: i32,
    ) -> i32;
    fn spud_project(
        b: *mut Device,
        matrix: *const u8,
        input: *const f32,
        output: *mut f32,
        rows: u32,
        cols: u32,
        kind: u32,
        elements: u32,
        bytes: u32,
    ) -> i32;
    fn spud_close(b: *mut Device);
}

pub(crate) fn check(code: i32) -> Result<()> {
    match code {
        0 => Ok(()),
        -2 => bail!("cannot query available physical memory"),
        -3 => bail!("cannot create DXGI factory"),
        -4 => bail!("cannot match HIP device LUID to DXGI adapter"),
        -5 => bail!("cannot query DXGI local budget"),
        -6 => bail!("cannot query process memory"),
        -7 => bail!("cannot query DXGI adapter description"),
        -8 => bail!("ambiguous DXGI adapter node mask"),
        _ => bail!("HIP error {code}"),
    }
}

pub const PORTABLE: bool = cfg!(feature = "portable");

pub fn build_hip_version() -> i32 {
    unsafe { spud_build_hip_version() }
}

fn compatible(build: i32, runtime: i32, portable: bool) -> bool {
    build == runtime || (portable && runtime > build && runtime / 10_000_000 == build / 10_000_000)
}

fn load_runtime() -> Result<()> {
    // Restrict both the HIP DLL and its imports to Windows' driver installation.
    // Never search PATH, a model directory, the current directory or a developer SDK.
    if PORTABLE {
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
        let dll: Vec<_> = "amdhip64_7.dll".encode_utf16().chain([0]).collect();
        if unsafe { LoadLibraryExW(dll.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .is_null()
        {
            return Err(std::io::Error::last_os_error()).context(
                "Cannot load amdhip64_7.dll from Windows System32. Install or update the AMD Radeon graphics driver, then restart Windows. The ROCm SDK is not required.",
            );
        }
        return Ok(());
    }
    let root = env::var_os("ROCM_PATH")
        .map(PathBuf::from)
        .or_else(|| {
            [
                env::var_os("VIRTUAL_ENV").map(PathBuf::from),
                env::var_os("USERPROFILE").map(|p| PathBuf::from(p).join(".venv-rocm")),
            ]
            .into_iter()
            .flatten()
            .map(|p| p.join("Lib/site-packages/_rocm_sdk_devel"))
            .find(|p| p.join("bin/amdhip64_7.dll").is_file())
        })
        .context("set ROCM_PATH to the developer SDK")?
        .canonicalize()?;
    let file = root.join("bin/amdhip64_7.dll");
    let dll: Vec<_> = file.as_os_str().encode_wide().chain([0]).collect();
    // Retain this SDK library for the process lifetime, before delayed imports.
    if unsafe { LoadLibraryExW(dll.as_ptr(), null_mut(), 0x1100) }.is_null() {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

pub fn validate_device(arch: &str, wave: i32, threads: i32) -> Result<()> {
    ensure!(
        arch.split(':').next() == Some("gfx1201") && wave == 32,
        "expected gfx1201 wave32, found {arch} wave{wave}"
    );
    ensure!(
        threads >= 1024,
        "resident kernels require 1024 threads per block"
    );
    Ok(())
}

fn device_index(value: Option<&std::ffi::OsStr>) -> Result<i32> {
    let Some(s) = value else { return Ok(-1) };
    let s = s.to_str().context("SPUD_HIP_DEVICE is not valid Unicode")?;
    ensure!(
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()),
        "invalid SPUD_HIP_DEVICE"
    );
    let index = s
        .parse::<i32>()
        .context("SPUD_HIP_DEVICE must be a nonnegative visible HIP ordinal")?;
    ensure!(index >= 0, "negative SPUD_HIP_DEVICE");
    Ok(index)
}

pub fn readings() -> Result<Readings> {
    let r = probe()?;
    validate_device(&r.arch, r.wave, r.max_threads)?;
    Ok(r)
}

fn runtime_version() -> Result<i32> {
    static RUNTIME: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let runtime = if let Some(&version) = RUNTIME.get() {
        version
    } else {
        let _init = INIT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(&version) = RUNTIME.get() {
            version
        } else {
            load_runtime()?;
            // Check the ABI before calling hipSetDevice or passing hipDeviceProp_t.
            let mut version = 0;
            check(unsafe { hipRuntimeGetVersion(&mut version) })?;
            let build = build_hip_version();
            if !compatible(build, version, PORTABLE) {
                if PORTABLE {
                    bail!(
                        "This build requires AMD driver HIP {build} or newer within HIP 7, found {version}. Update the AMD graphics driver."
                    );
                }
                bail!("HIP runtime {version} and SDK {build} version mismatch");
            }
            *RUNTIME.get_or_init(|| version)
        }
    };
    Ok(runtime)
}

pub fn devices() -> Result<Vec<(i32, String)>> {
    runtime_version()?;
    let mut count = 0;
    check(unsafe { hipGetDeviceCount(&mut count) })?;
    let mut devices = Vec::new();
    for ordinal in 0..count {
        // Zero initialization supplies the trailing NUL for both fixed-size buffers.
        let mut raw: Raw = unsafe { std::mem::zeroed() };
        check(unsafe { spud_device_info(ordinal, &mut raw) })?;
        let arch = CStr::from_bytes_until_nul(&raw.arch)?.to_string_lossy();
        let name = CStr::from_bytes_until_nul(&raw.name)?.to_string_lossy();
        if validate_device(&arch, raw.wave, raw.max_threads).is_ok() {
            devices.push((
                ordinal,
                format!(
                    "HIP {ordinal}  {name}  {arch}  {:.1} GiB",
                    raw.hip_total as f64 / 1073741824.
                ),
            ));
        }
    }
    Ok(devices)
}

pub fn probe() -> Result<Readings> {
    let runtime = runtime_version()?;
    let mut raw: Raw = unsafe { std::mem::zeroed() };
    raw.runtime = runtime;
    let requested = device_index(std::env::var_os("SPUD_HIP_DEVICE").as_deref())?;
    check(unsafe { spud_readings(&mut raw, requested) })?;
    let arch = CStr::from_bytes_until_nul(&raw.arch)?
        .to_string_lossy()
        .into_owned();
    let name = CStr::from_bytes_until_nul(&raw.name)?
        .to_string_lossy()
        .into_owned();
    let v = raw.display_driver;
    Ok(Readings {
        name,
        arch,
        wave: raw.wave,
        runtime: raw.runtime,
        driver: raw.driver,
        compute_units: raw.compute_units,
        mapped_host: raw.mapped_host != 0,
        max_threads: raw.max_threads,
        device_id: raw.device_id,
        revision: raw.revision,
        display_driver: format!(
            "{}.{}.{}.{}",
            v >> 48,
            (v >> 32) & 65535,
            (v >> 16) & 65535,
            v & 65535
        ),
        hip_free: raw.hip_free,
        hip_total: raw.hip_total,
        dxgi_budget: raw.dxgi_budget,
        dxgi_used: raw.dxgi_used,
        dxgi_shared_budget: raw.dxgi_shared_budget,
        dxgi_shared_used: raw.dxgi_shared_used,
        host_free: raw.host_free,
        host_total: raw.host_total,
        working_set: raw.working_set,
        peak_working_set: raw.peak_working_set,
        private_bytes: raw.private_bytes,
        peak_commit: raw.peak_commit,
    })
}
impl Device {
    pub fn open() -> Result<Self> {
        Self::load(true)
    }
    pub fn quants_module(&self) -> *mut c_void {
        self.handles[8]
    }
    pub fn dense_module(&self) -> *mut c_void {
        self.handles[7]
    }
    pub fn mmq_module(&self) -> *mut c_void {
        self.handles[6]
    }
    pub fn vision_module(&self) -> *mut c_void {
        self.handles[5]
    }
    pub fn module(&self) -> *mut c_void {
        self.handles[0]
    }
    pub fn load(streaming: bool) -> Result<Self> {
        Self::load_unit(streaming.into())
    }
    pub fn dense() -> Result<Self> {
        Self::load_unit(2)
    }
    fn load_unit(mode: i32) -> Result<Self> {
        let info = readings()?;
        eprintln!(
            "{} | {} wave{} | HIP {}",
            info.name, info.arch, info.wave, info.runtime
        );
        const DENSE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gqa16.hsaco"));
        #[cfg(not(test))]
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.hsaco"));
        #[cfg(test)]
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/test-kernels.hsaco"));
        #[cfg(not(test))]
        const MMQ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mmq.hsaco"));
        #[cfg(test)]
        const MMQ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/test-mmq.hsaco"));
        const QUANTS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quants.hsaco"));
        const VISION: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision.hsaco"));
        let mut device = Self {
            handles: [null_mut(); 9],
        };
        check(unsafe {
            spud_open(
                &mut device,
                IMAGE.as_ptr(),
                VISION.as_ptr(),
                MMQ.as_ptr(),
                DENSE.as_ptr(),
                QUANTS.as_ptr(),
                mode,
            )
        })?;
        Ok(device)
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe { spud_close(self) }
    }
}

pub use spud_format::capabilities::projection_kind;

impl Gemv for Device {
    fn gemv(&mut self, enc: Encoding, packed: &[u8], x: &[f32], y: &mut [f32]) -> Result<()> {
        ensure!(!self.handles[1].is_null(), "streaming buffers unavailable");
        let kind = projection_kind(enc)
            .filter(|&k| k < 10)
            .with_context(|| format!("no HIP projection for {enc:?}"))?;
        let (n, b) = enc.block();
        ensure!(
            packed.len() <= 8 << 20
                && x.len() <= 1 << 18
                && y.len() <= 1 << 18
                && enc.bytes(&[x.len() as u64, y.len() as u64])? == packed.len() as u64,
            "invalid HIP matrix chunk"
        );
        // The shape check also bounds rows*cols below 2^32 for every supported encoding.
        check(unsafe {
            spud_project(
                self,
                packed.as_ptr(),
                x.as_ptr(),
                y.as_mut_ptr(),
                y.len() as u32,
                x.len() as u32,
                kind,
                n as u32,
                b as u32,
            )
        })
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod graph;
