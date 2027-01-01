//! Directory and operator preflight only. No tensor payloads or device launches.
use super::*;
use spud_format::capabilities;

fn checked(result: &Result<()>) -> Value {
    match result {
        Ok(()) => json!({"status":"passed"}),
        Err(e) => json!({"status":"failed","reason":format!("{e:#}")}),
    }
}

// The normal simulated planner prices even packs that the native backend cannot
// execute. Only --explain asks for static kernel coverage in that mode.
fn kernels(tensors: &[Tensor], k: Kernels, mtp: bool) -> (Value, Result<()>) {
    let inventory: Vec<_> = tensors.iter().map(Into::into).collect();
    let decoder = capabilities::check_decoder(&inventory, k.rdna4, k.device_routing);
    let draft = mtp.then(|| capabilities::check_mtp(&inventory));
    let report = json!({
        "scope":"static_native_hip", "version":capabilities::VERSION,
        "rdna4":k.rdna4, "device_routing":k.device_routing,
        "decoder":checked(&decoder),
        "mtp": draft.as_ref().map(checked).unwrap_or_else(|| json!({"status":"not_selected"})),
    });
    (report, decoder.and(draft.unwrap_or(Ok(()))))
}

fn direct_coverage(supported: &Result<()>, companion: bool) -> Value {
    let mtp = if companion {
        let status = if supported.is_ok() {
            "passed"
        } else {
            "not_confirmed"
        };
        json!({"kind":"companion","scope":"combined_inventory","status":status})
    } else {
        json!({"status":"not_selected"})
    };
    json!({"scope":"static_native_hip","decoder":checked(supported),"mtp":mtp})
}

pub(super) fn attach(
    report: &mut Value,
    pack: Option<&Model>,
    args: &Options,
    mut result: Result<()>,
) -> Result<()> {
    // A failed open can mean either file was missing, an invalid directory or
    // a PLE length mismatch. Do not infer which checks passed from error text.
    let mut source = json!({"status":"failed","directory":"not_confirmed"});
    let mut coverage = json!({"status":"not_checked"});
    if let Some(pack) = pack {
        let m = &pack.inventory;
        source = json!({
            "status":"passed", "format":if pack.is_gguf(){"GGUF"}else{"SPUDPACK"}, "model":m.model,
            "required":m.required, "features":m.features, "tensor_count":m.tensors.len(),
            "directory":"validated", "directory_sha256":if pack.is_gguf(){"not_embedded"}else{"checked"},
            "graph_and_tensor_specs":"checked", "layout_and_bounds":"checked",
            "spudple_length":if m.ple.is_some() {"checked"}else{"not_required"}, "ple_encoding":pack.ple_encoding(),
        });
        if pack.spec.is_qwen4() {
            let (checks, supported) =
                kernels(&m.tensors, args.limits.kernels, args.depth.enabled());
            coverage = checks;
            result = result.and(supported);
        } else if pack.spec.is_nemochonk() || pack.spec.dense_rules.is_some() {
            let nano = pack.spec.is_nemochonk();
            let supported = if nano {
                tiers::check_nemochonk(pack)
            } else {
                tiers::check_dense(pack)
            };
            coverage = direct_coverage(&supported, nano && pack.spec.mtp.is_some());
            result = result.and(supported);
        } else {
            coverage =
                json!({"decoder":{"status":"reference_only"},"mtp":{"status":"not_selected"}});
        }
    }
    let simulated = args.simulate_gpu_mib.is_some();
    let placement = &report["placement"];
    let capacity = if placement.is_object() {
        json!({
            "status":"estimated", "mode":if simulated { "simulated" } else { "live_budget" },
            "fits":report["fits"], "gpu_deficit":placement["gpu_deficit"],
            "host_deficit":placement["host_deficit"], "units":"bytes",
        })
    } else {
        json!({"status":"not_checked"})
    };
    // A trial can fail before calculate() checks the hardware. Reading a
    // budget, profile or identity alone does not establish compatibility.
    let hardware = if simulated {
        "skipped_simulation"
    } else if cfg!(feature = "hip") && placement.is_object() && report["error"].is_null() {
        "passed"
    } else {
        "not_confirmed"
    };
    if report.is_null() {
        *report = json!({"schema":1, "ctx":args.limits.ctx, "fits":null,
            "error":if pack.is_none() { "open_pack_or_directory" } else { "preflight" }});
    }
    report["explanation"] = json!({
        "schema":1, "preflight":checked(&result), "pack":source,
        "kernels":coverage, "hardware":hardware, "capacity":capacity,
        "payload":match pack {
            Some(p) if !simulated && p.is_gguf() && p.spec.ple.is_some()=>"fingerprinted_and_ple_verified",
            Some(p) if !simulated && p.is_gguf()=>"fingerprinted",
            _=>"not_verified"
        }, "performance":"not_measured", "quality":"not_evaluated",
    });
    result
}

#[cfg(test)]
mod tests;
