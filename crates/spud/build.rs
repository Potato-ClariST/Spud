#[cfg(feature = "hip")]
#[path = "../../build/amdgpu.rs"]
mod amdgpu;
#[cfg(feature = "hip")]
#[path = "../../build/hip.rs"]
mod hip;

#[cfg(feature = "hip")]
#[path = "src/plan/qwen4_attention.rs"]
mod qwen4_attention;

#[cfg(feature = "hip")]
fn write_attention_header() {
    use qwen4_attention::*;
    let dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    println!("cargo::rerun-if-changed=src/plan/qwen4_attention.rs");
    let header = format!(
        "namespace qwen4 {{
            constexpr unsigned kv_heads = {KV_HEADS}, heads = {QUERY_HEADS}, width = {WIDTH};
            constexpr unsigned query_row = {QUERY_ROW}, output_row = {OUTPUT_ROW}, partial = {PARTIAL};
            constexpr unsigned page_size = {PAGE_SIZE}, top_pages = {TOP_PAGES}, selected = {SELECTED};
            constexpr unsigned position_stride = {POSITION_STRIDE}, error_word = {ERROR_WORD};
        }}\n"
    );
    std::fs::write(dir.join("qwen4_attention.hpp"), header).expect("write attention ABI");
}

fn main() {
    #[cfg(feature = "hip")]
    {
        // On MSVC an unoptimized CLI with all HIP options can exhaust the
        // default main stack constructing clap commands, even for --help.
        // Reserve virtual address space only for the debug executable.
        if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
            && std::env::var("OPT_LEVEL").as_deref() == Ok("0")
        {
            println!("cargo::rustc-link-arg-bin=spud=/STACK:16777216");
        }
        write_attention_header();
        hip::compile("gemv.hip", "runtime.cpp");
        write_kernel_specs(false);
        write_kernel_specs(true);
        if cfg!(feature = "dflash-eval") {
            for path in ["dflash.hip", "dflash_quant.hip", "dflash_select.hpp"] {
                println!("cargo::rerun-if-changed={path}");
            }
        }
        println!("cargo::rerun-if-changed=gqa16.hip");
        println!("cargo::rerun-if-changed=gqa16_replay.hip");
        println!("cargo::rerun-if-changed=ops");
        println!("cargo::rerun-if-changed=dense_operand.hpp");
        println!("cargo::rerun-if-changed=dense_math.hpp");
        println!("cargo::rerun-if-changed=mmvq.hpp");
        println!("cargo::rerun-if-changed=experts.hpp");
        println!("cargo::rerun-if-changed=attention.hpp");
        for path in [
            "mmq.hip",
            "quants.hip",
            "attention_ops.hip",
            "routed.hip",
            "sample.hip",
            "ggml.hip",
            "strata.hip",
            "qsa.hip",
            "basin.hip",
            "gqa.hip",
            "decode.hip",
        ] {
            println!("cargo::rerun-if-changed={path}");
        }
        println!("cargo::rerun-if-changed=resident.hip");
        println!("cargo::rerun-if-changed=vision.hip");
        println!("cargo::rerun-if-changed=prefill.hip");
        println!("cargo::rerun-if-changed=prompt.hip");
        println!("cargo::rerun-if-changed=prompt16.hip");
        println!("cargo::rerun-if-changed=prompt_hc.hip");
        println!("cargo::rerun-if-changed=kernels/shared");
        println!("cargo::rerun-if-changed=prompt16.hpp");
        println!("cargo::rerun-if-changed=prompt16_formats.hip");
        println!("cargo::rerun-if-changed=wmma_window.hpp");
        println!("cargo::rerun-if-changed=prompt16_experts.hip");
        println!("cargo::rerun-if-changed=prompt16_experts.hpp");
        println!("cargo::rerun-if-changed=ple.hpp");
        println!("cargo::rustc-link-lib=psapi");
        println!("cargo::rustc-link-lib=dxgi");
    }
}

// The code object is authoritative for argument widths, pointer slots and
// launch bounds. Generate one exact symbol table for the selected features.
#[cfg(feature = "hip")]
fn write_kernel_specs(tests: bool) {
    use std::{collections::HashSet, env, fmt::Write, path::PathBuf};
    println!("cargo::rerun-if-changed=../../build/amdgpu.rs");
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut src = String::from(
        "pub(super) fn kernel_index(name:&CStr)->Result<usize>{ Ok(match name.to_bytes(){\n",
    );
    let mut specs = String::new();
    let mut symbols = HashSet::new();
    for module in ["kernels", "vision", "mmq", "gqa16", "quants"] {
        let prefix = if tests && matches!(module, "kernels" | "mmq") {
            "test-"
        } else {
            ""
        };
        let data = std::fs::read(dir.join(format!("{prefix}{module}.hsaco"))).unwrap();
        for kernel in amdgpu::parse(&data).unwrap_or_else(|e| panic!("{module}: {e:#}")) {
            let name = kernel.name.as_str();
            let signature = &kernel.signature;
            let max = kernel.max;
            assert!(symbols.insert(name.to_owned()), "duplicate symbol {name}");
            let (waves, lds): (usize, u32) = match name {
                "mmq_dense_iq2s_128" => (8, 61952),
                "mmq_dense_iq3xxs_128"
                | "mmq_dense_iq3s_128"
                | "mmq_dense_q8_128"
                | "mmq_dense_q5_128"
                | "mmq_dense_q6_128"
                | "mmq_dense_q4_128" => (8, 61440),
                "mmq_iq4_32" | "mmq_q4_32" | "mmq_iq4_glu" | "mmq_q8" | "mmq_q5" | "mmq_q6"
                | "mmq_iq3" | "mmq_iq4" | "mmq_q4" | "mmq_q8_16" | "mmq_q5_16" | "mmq_q6_16"
                | "mmq_iq3xxs_16" | "mmq_iq2s_16" | "mmq_iq2xs_16" | "mmq_iq2xxs_16"
                | "mmq_iq3xxs_64" | "mmq_iq2s_64" | "mmq_iq3_64" | "mmq_iq4_64" | "mmq_q4_64"
                | "mmq_q8_full" | "mmq_q4_adaptive" | "mmq_q5_adaptive" | "mmq_q6_adaptive" => {
                    (4, 32768)
                }
                "mmq_op_17" => (4, 35072),
                _ if name.starts_with("mmq_op_") => (4, 32768),
                _ if name.starts_with("mmq_tile_") => {
                    (if name.ends_with("_128") { 8 } else { 4 }, 0)
                }
                _ if name.starts_with("mmq_") => panic!("define geometry for {name}"),
                _ => (0, 0),
            };
            assert!(
                kernel
                    .fixed
                    .checked_add(lds)
                    .is_some_and(|bytes| bytes <= 65536),
                "LDS budget exceeded for {name}"
            );
            assert!(
                waves * 32 <= max,
                "wave geometry exceeds workgroup for {name}"
            );
            assert!(signature.len() <= 16, "more than 16 arguments for {name}");
            let unit = match module {
                "gqa16" => "Dense",
                "vision" => "Vision",
                "mmq" => "Mmq",
                "quants" => "Quants",
                _ => "Core",
            };
            writeln!(src, "b\"{name}\"=>{},", symbols.len() - 1).unwrap();
            writeln!(specs,"KernelSpec{{name:c\"{name}\",signature:b\"{signature}\",max:{max},waves:{waves},lds:{lds},unit:Unit::{unit}}},").unwrap();
        }
    }
    src.push_str("_=>anyhow::bail!(\"unknown HIP kernel {:?}\",name),})}\n");
    writeln!(
        src,
        "pub(super) const KERNEL_COUNT:usize={};",
        symbols.len()
    )
    .unwrap();
    writeln!(
        src,
        "pub(super) static KERNELS:[KernelSpec;KERNEL_COUNT]=[\n{specs}];"
    )
    .unwrap();
    std::fs::write(
        dir.join(if tests {
            "test-kernels.rs"
        } else {
            "kernels.rs"
        }),
        src,
    )
    .unwrap();
}
