//! Development probe for the actual Rust -> HIP -> gfx1201 execution path.
mod measure;

use std::{
    env,
    ffi::{CStr, c_char, c_void},
    os::windows::ffi::OsStrExt,
    path::PathBuf,
    ptr::null_mut,
};

type Handle = *mut c_void;
const DEVICE_TO_HOST: i32 = 2;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: Handle, flags: u32) -> Handle;
}

unsafe extern "C" {
    fn hipGetErrorString(code: i32) -> *const c_char;
    fn hipSetDevice(device: i32) -> i32;
    fn hipRuntimeGetVersion(version: *mut i32) -> i32;
    fn spud_device_info(device: i32, name: *mut u8, arch: *mut u8, wave: *mut i32) -> i32;
    fn hipModuleLoadData(module: *mut Handle, image: *const u8) -> i32;
    fn hipModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> i32;
    fn hipModuleLaunchKernel(
        function: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        params: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
    fn hipDeviceSynchronize() -> i32;
    fn hipMalloc(device: *mut Handle, bytes: usize) -> i32;
    fn hipHostMalloc(host: *mut Handle, bytes: usize, flags: u32) -> i32;
    fn hipHostFree(host: Handle) -> i32;
    fn hipMemcpy(dst: Handle, src: Handle, bytes: usize, kind: i32) -> i32;
    fn hipFree(device: Handle) -> i32;
    fn hipModuleUnload(module: Handle) -> i32;
}

fn check(call: &str, status: i32) -> Result<(), String> {
    if status == 0 {
        return Ok(());
    }
    // HIP owns the NUL-terminated string for its error codes.
    let message = unsafe { hipGetErrorString(status) };
    if message.is_null() {
        return Err(format!("{call} failed ({status})"));
    }
    let text = unsafe { CStr::from_ptr(message) };
    Err(format!(
        "{call} failed ({status}): {}",
        text.to_string_lossy()
    ))
}

struct DeviceBuffer(Handle);

impl DeviceBuffer {
    fn new(bytes: usize) -> Result<Self, String> {
        let mut ptr = null_mut();
        check("hipMalloc", unsafe { hipMalloc(&mut ptr, bytes) })?;
        Ok(Self(ptr))
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe { hipFree(self.0) };
    }
}

struct Module(Handle);

impl Module {
    fn load() -> Result<Self, String> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.hsaco"));
        let mut module = null_mut();
        check("hipModuleLoadData", unsafe {
            hipModuleLoadData(&mut module, IMAGE.as_ptr())
        })?;
        Ok(Self(module))
    }

    fn function(&self, name: &CStr) -> Result<Handle, String> {
        let mut function = null_mut();
        check("hipModuleGetFunction", unsafe {
            hipModuleGetFunction(&mut function, self.0, name.as_ptr())
        })?;
        Ok(function)
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { hipModuleUnload(self.0) };
    }
}

// The caller supplies a live function, valid grid and matching kernel arguments.
unsafe fn launch(
    function: Handle,
    blocks: u32,
    threads: u32,
    args: &mut [Handle],
) -> Result<(), String> {
    check("hipModuleLaunchKernel", unsafe {
        hipModuleLaunchKernel(
            function,
            blocks,
            1,
            1,
            threads,
            1,
            1,
            0,
            null_mut(),
            args.as_mut_ptr(),
            null_mut(),
        )
    })?;
    check("hipDeviceSynchronize", unsafe { hipDeviceSynchronize() })
}

fn validate_device(arch: &str, wave: i32) -> Result<(), String> {
    if arch.split(':').next() != Some("gfx1201") || wave != 32 {
        return Err(format!("Expected gfx1201 wave32, found {arch} wave{wave}"));
    }
    Ok(())
}

fn init() -> Result<(String, i32), String> {
    let sdk = PathBuf::from(env::var_os("ROCM_PATH").ok_or("Set ROCM_PATH to the SDK root")?);
    let dll = sdk.join("bin/amdhip64_7.dll");
    let name: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
    // Limit dependency lookup to the SDK DLL directory and Windows defaults.
    // Keep the runtime loaded for the lifetime of this short-lived process.
    const SEARCH_DLL_LOAD_DIR: u32 = 0x100;
    const SEARCH_DEFAULT_DIRS: u32 = 0x1000;
    let library = unsafe {
        LoadLibraryExW(
            name.as_ptr(),
            null_mut(),
            SEARCH_DLL_LOAD_DIR | SEARCH_DEFAULT_DIRS,
        )
    };
    if library.is_null() {
        return Err(format!(
            "{}: {}",
            dll.display(),
            std::io::Error::last_os_error()
        ));
    }

    let mut name = [0; 256];
    let mut arch = [0; 256];
    let mut wave = 0;
    let mut runtime = 0;
    unsafe {
        check("hipSetDevice", hipSetDevice(0))?;
        check("hipRuntimeGetVersion", hipRuntimeGetVersion(&mut runtime))?;
        check(
            "hipGetDeviceProperties",
            spud_device_info(0, name.as_mut_ptr(), arch.as_mut_ptr(), &mut wave),
        )?;
    }
    let arch = CStr::from_bytes_until_nul(&arch)
        .map_err(|_| "Invalid device architecture")?
        .to_string_lossy();
    validate_device(&arch, wave)?;
    let name = CStr::from_bytes_until_nul(&name)
        .map_err(|_| "Invalid device name")?
        .to_string_lossy();
    eprintln!(
        "{name} | {arch} wave{wave} | HIP {runtime} | {}",
        dll.display()
    );
    Ok((name.into_owned(), runtime))
}

fn check_wave(module: &Module, runtime: i32) -> Result<(), String> {
    const LANES: usize = 128;
    let function = module.function(c"check_wave")?;
    let mut output = [0u32; LANES + 1];
    let bytes = size_of_val(&output);
    let mut buffer = DeviceBuffer::new(bytes)?;
    let mut seed = 0x5350_5544u32;

    // All kernel arguments point to live host variables. The module and device
    // allocation outlive synchronization and the blocking copy back to Rust.
    unsafe {
        let mut args = [(&raw mut buffer.0).cast(), (&raw mut seed).cast()];
        launch(function, 2, 64, &mut args)?;
        check(
            "hipMemcpy",
            hipMemcpy(output.as_mut_ptr().cast(), buffer.0, bytes, DEVICE_TO_HOST),
        )?;
    }

    if output[LANES] != runtime as u32 {
        return Err(format!(
            "HIP headers {} differ from runtime {runtime}",
            output[LANES]
        ));
    }
    for (i, &actual) in output[..LANES].iter().enumerate() {
        let expected = (i as u32 ^ 1 ^ seed) + 32;
        if actual != expected {
            return Err(format!("Lane {i} returned {actual}, expected {expected}"));
        }
    }
    eprintln!("gfx1201 wave32 passed: all {LANES} values match the CPU.");
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let file = match args.as_slice() {
        [] => None,
        [flag, path] if flag == "--measure" => Some(measure::Storage::open(path)?),
        _ => return Err("Usage: spud-hip-smoke [--measure FILE]".into()),
    };
    let (name, runtime) = init()?;
    let module = Module::load()?;
    check_wave(&module, runtime)?;
    if let Some(file) = file {
        measure::run(&module, &name, runtime, file)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_exact_architecture_and_wave_size() {
        assert!(validate_device("gfx1201", 32).is_ok());
        assert!(validate_device("gfx1201:xnack-", 32).is_ok());
        assert!(validate_device("gfx12010", 32).is_err());
        assert!(validate_device("gfx1200", 32).is_err());
        assert!(validate_device("gfx1201", 64).is_err());
    }
}
