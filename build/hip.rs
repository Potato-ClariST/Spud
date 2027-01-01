use std::{env, path::PathBuf, process::Command};

pub fn track_tree(root: &std::path::Path) {
    let mut entries: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            track_tree(&path);
        } else {
            println!("cargo::rerun-if-changed={}", path.display());
        }
    }
}

pub fn compile(kernel: &str, host: &str) {
    assert_eq!(env::var("TARGET").unwrap(), "x86_64-pc-windows-msvc");
    println!("cargo::rerun-if-env-changed=ROCM_PATH");
    println!("cargo::rerun-if-changed={kernel}");
    println!("cargo::rerun-if-changed={host}");
    let root = PathBuf::from(env::var_os("ROCM_PATH").expect("Set ROCM_PATH to the ROCm SDK root"));
    let llvm = root.join("lib/llvm");
    let compiler = llvm.join("bin/clang++.exe");
    let bitcode = llvm.join("amdgcn/bitcode");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("kernels.hsaco");
    for file in [
        &compiler,
        &bitcode.join("oclc_isa_version_1201.bc"),
        &root.join("include/hip/hip_version.h"),
        &root.join("include/hip/hip_runtime_api.h"),
        &root.join("lib/amdhip64.lib"),
    ] {
        assert!(file.is_file(), "Missing SDK file {}", file.display());
        println!("cargo::rerun-if-changed={}", file.display());
    }

    // Use the SDK's actual hipDeviceProp_t layout instead of reproducing it in Rust.
    let device = output.with_file_name("device.obj");
    let status = Command::new(&compiler)
        .args(["-O2", "-std=c++17", "-D__HIP_PLATFORM_AMD__", "-I"])
        .arg(root.join("include"))
        .args(["-c", host, "-o"])
        .arg(&device)
        .status()
        .expect("Could not start AMD Clang");
    assert!(status.success(), "HIP host compilation failed");
    println!("cargo::rustc-link-arg={}", device.display());

    let mut units = vec![(kernel, output.clone())];
    if kernel == "gemv.hip" {
        track_tree(std::path::Path::new("../../third_party/llama.cpp/ggml"));
        track_tree(std::path::Path::new("ops"));
        // Rust unit tests opt in via #[link]. A normal CLI never links this archive.
        let test = output.with_file_name("ple_test.obj");
        let archive = output.with_file_name("ple_test.lib");
        assert!(
            Command::new(&compiler)
                .args([
                    "-std=c++17",
                    "-DSPUD_TEST",
                    "-x",
                    "c++",
                    "-include",
                    "windows.h",
                    "-c",
                    "ple.hpp",
                    "-o"
                ])
                .arg(&test)
                .status()
                .expect("compile host tests")
                .success()
        );
        assert!(
            Command::new(llvm.join("bin/llvm-lib.exe"))
                .arg(format!("/out:{}", archive.display()))
                .arg(test)
                .status()
                .expect("archive host tests")
                .success()
        );
        println!(
            "cargo::rustc-link-search=native={}",
            output.parent().unwrap().display()
        );
        units.push(("gqa16.hip", output.with_file_name("gqa16.hsaco")));
        units.push(("mmq.hip", output.with_file_name("mmq.hsaco")));
        units.push(("quants.hip", output.with_file_name("quants.hsaco")));
        units.push(("vision.hip", output.with_file_name("vision.hsaco")));
        // Build-script cfg(test) is unrelated to the consumer. Only the Rust
        // test target embeds these two extended code objects.
        units.push(("gemv.hip", output.with_file_name("test-kernels.hsaco")));
        units.push(("mmq.hip", output.with_file_name("test-mmq.hsaco")));
        println!("cargo::rerun-if-changed=wave.hpp");
    }
    // The units are independent. Compile them side by side.
    let mut jobs = Vec::new();
    let mut failed = Vec::new();
    let limit = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    for (unit, output) in units {
        let mut command = Command::new(&compiler);
        if output
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("test-")
        {
            command.arg("-DSPUD_TEST");
        }
        if kernel == "gemv.hip" {
            if env::var_os("CARGO_FEATURE_BASIN_FOUR").is_some() {
                command.arg("-DSPUD_BASIN_FOUR");
            }
            if env::var_os("CARGO_FEATURE_REPLAY").is_some() {
                command.arg("-DSPUD_REPLAY");
            }
            if env::var_os("CARGO_FEATURE_DFLASH_EVAL").is_some() {
                command.arg("-DSPUD_DFLASH");
            }
            if env::var_os("CARGO_FEATURE_MATRIX_TRIAL").is_some() {
                command.arg("-DSPUD_MATRIX_TRIAL");
            }
            if unit == "quants.hip" && env::var_os("CARGO_FEATURE_WMMA_TRIAL").is_some() {
                command.arg("-DSPUD_WMMA_TRIAL");
            }
            command
                .args([
                    "-std=c++17",
                    "-I../../third_party/llama.cpp/ggml/include",
                    "-I../../third_party/llama.cpp/ggml/src",
                    "-I",
                ])
                .arg(root.join("include"))
                .arg("-I")
                .arg(output.parent().unwrap());
        }
        let job = command
            .args([
                "-O3",
                "-x",
                "hip",
                "--offload-arch=gfx1201",
                "--offload-device-only",
                "--no-gpu-bundle-output",
                "-c",
                unit,
                "-o",
            ])
            .arg(output)
            .arg(format!("--rocm-path={}", root.display()))
            .arg(format!("--rocm-device-lib-path={}", bitcode.display()))
            .spawn()
            .expect("Could not start AMD Clang");
        jobs.push((unit, job));
        if jobs.len() >= limit {
            let (unit, mut child) = jobs.remove(0);
            if !child
                .wait()
                .expect("Could not wait for AMD Clang")
                .success()
            {
                failed.push(unit);
            }
        }
    }
    // Reap every compiler before reporting the first failure.
    failed.extend(jobs.into_iter().filter_map(|(unit, mut job)| {
        let status = job.wait().expect("Could not wait for AMD Clang");
        (!status.success()).then_some(unit)
    }));
    assert!(
        failed.is_empty(),
        "HIP device compilation failed for {failed:?}"
    );
    // Load the selected SDK explicitly before the first HIP call. System32 can
    // contain a different amdhip64_7.dll with the same file version.
    println!(
        "cargo::rustc-link-search=native={}",
        root.join("lib").display()
    );
    println!("cargo::rustc-link-lib=amdhip64");
    println!("cargo::rustc-link-lib=delayimp");
    println!("cargo::rustc-link-arg=/DELAYLOAD:amdhip64_7.dll");
}
