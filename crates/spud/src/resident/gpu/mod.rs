// SPDX-License-Identifier: Apache-2.0
// Adapted portions Copyright 2026 Deadcode and the radiance contributors.
// Modified by the Spud contributors for Rust GPU resource management and launch validation. See THIRD_PARTY.md.
//! Single device, one ordered compute stream and optional HIP copy streams.
//! Kernel arguments are device addresses or unsigned 32-bit scalars, passed
//! by address on little-endian x64.
use super::profile::Profile;
mod verify_costs;
use crate::hip::{Device, check};
use anyhow::{Context, Result, ensure};
use std::time::Instant;
use std::{
    cell::RefCell,
    ffi::{CStr, c_void},
    ptr::null_mut,
};
pub(super) use verify_costs::VerifyCosts;

pub(in crate::resident) mod basin;
mod graph;
mod host;
pub(super) use graph::Graph;
mod launch;
mod memory;
mod pages;
#[cfg(feature = "matrix-trial")]
pub(super) mod prompt;
mod routes;
pub(super) use routes::CountMailbox;
pub use routes::RouteMailbox;
#[cfg(test)]
mod tape;
mod transfer;
pub use host::*;
pub(super) use launch::Argument;
use launch::*;
pub use memory::*;
pub(in crate::resident) use pages::{PageCopy, PageGrid};
pub use transfer::*;
const HIP_ERROR_NOT_READY: i32 = 600;
pub(super) const HIP_ERROR_OUT_OF_MEMORY: i32 = 2;
type Handle = *mut c_void;
unsafe extern "C" {
    fn hipMalloc(out: *mut Handle, bytes: usize) -> i32;
    fn hipFree(p: Handle) -> i32;
    fn hipHostMalloc(out: *mut Handle, bytes: usize, flags: u32) -> i32;
    fn hipHostGetDevicePointer(out: *mut Handle, host: Handle, flags: u32) -> i32;
    fn hipHostFree(p: Handle) -> i32;
    fn hipMemcpy(dst: Handle, src: *const c_void, n: usize, direction: i32) -> i32;
    fn hipMemset(dst: Handle, c: i32, n: usize) -> i32;
    fn hipModuleGetFunction(out: *mut Handle, module: Handle, name: *const i8) -> i32;
    fn hipModuleLaunchKernel(
        f: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
    fn hipDeviceSynchronize() -> i32;
    fn hipStreamQuery(stream: Handle) -> i32;
}

pub struct Diagnostics {
    pub profile: Option<RefCell<Profile>>,
    #[cfg(test)]
    pub(super) retrieval: Option<RefCell<super::trace::Retrieval>>,
    #[cfg(test)]
    pub repeat: &'static [&'static str],
    pub sync_kernel_costs: bool,
    pub(super) verify_costs: Option<RefCell<VerifyCosts>>,
    pub(super) prefill_costs: Option<RefCell<VerifyCosts>>,
    pub submissions: Option<RefCell<super::profile::Costs>>,
    pub(super) host_costs: Option<std::rc::Rc<RefCell<super::profile::HostCosts>>>,
    #[cfg(test)]
    pub mmq_repeats: u64,
    pub mmq_rows: std::cell::Cell<[usize; 3]>,
    pub(super) q8_cost: Option<RefCell<super::profile::PackReport>>,
    #[cfg(test)]
    pub shared_groups: std::cell::Cell<[usize; 2]>,
    #[cfg(test)]
    pub prompt_audit: Option<RefCell<super::prompt::Audit>>,
}
impl Diagnostics {
    pub(super) fn reset_prompt_probes(&mut self) {
        if let Some(probe) = &mut self.prefill_costs {
            probe.get_mut().reset();
        }
        if let Some(costs) = &self.host_costs {
            costs.take();
        }
    }
}
pub struct KernelPolicy {
    #[cfg(feature = "matrix-trial")]
    pub decode: crate::ops::decode::Trial,
    pub delta_tails: Option<[Span; 2]>,
    pub scan: bool,
    #[cfg(test)]
    pub scalar_attention: bool,
    pub packed_kv: bool,
    pub single_scores: bool,
    pub wmma_scores: bool,
    pub wide_experts: bool,
    #[cfg(test)]
    pub adaptive_mmq: bool,
    pub paired_mmq: bool,
    pub split_mmq: bool,
    pub indexed_mmq: bool,
    /// FP16 activations for long prompt tiles, see prompt16.hip.
    pub prompt16: bool,
    #[cfg(feature = "matrix-trial")]
    pub matrix: super::weights::quant::MatrixTrial,
    #[cfg(feature = "wmma-trial")]
    pub short_iq3: bool,
    #[cfg(feature = "wmma-trial")]
    pub window_trial: super::weights::quant::WindowTrial,
    #[cfg(all(test, feature = "replay"))]
    pub reuse_mmq: bool,
    #[cfg(test)]
    pub shared_q8_prompt: bool,
    pub cpu_experts: bool,
    pub cpu_short_tiles: bool,
    pub compact_routing: bool,
    pub gpu_prompt_groups: bool,
    pub(super) reuse_prefill: Option<super::reuse::Schedule>,
    pub gpu_prompt_softmax: bool,
    pub early_stage: bool,
    pub stage_triples: usize,
    pub host_gather: bool,
    #[cfg(all(test, feature = "replay"))]
    pub trial: super::weights::quant::ExpertKernels,
    pub fused_decode: bool,
}
pub struct Gpu {
    capture: std::cell::Cell<Handle>,
    pub verifying: bool,
    pub packed_iq: std::collections::HashSet<u64>,
    #[cfg(test)]
    trace: RefCell<Option<tape::Trace>>,
    pub(super) spill: Option<super::spill::Ring>,
    pub policy: KernelPolicy,
    pub diagnostics: Diagnostics,
    pub(super) window_cache_invalid: std::cell::Cell<bool>,
    pub(super) images: Vec<super::vision::Image>,
    pub(super) counts: RefCell<Option<CountMailbox>>,
    module: Device,
    kernels: [Handle; KERNEL_COUNT],
    symbols: SymbolIndex<512>,
    allocations: Vec<Span>,
    dynamic_pool: Option<Span>,
    pub bytes: usize,
    pub quant: Option<Span>,
    // Live mutable cache and the disjoint prefix images for this window.
    pub window: Option<(Span, [Span; 8])>,
}

impl Gpu {
    pub fn open() -> Result<Self> {
        Self::open_unit(false)
    }
    pub fn open_dense() -> Result<Self> {
        Self::open_unit(true)
    }
    fn open_unit(dense: bool) -> Result<Self> {
        let module = if dense {
            Device::dense()?
        } else {
            Device::load(false)?
        };
        let kernels = load_kernels(&module, dense)?;
        Ok(Self {
            spill: None,
            window_cache_invalid: std::cell::Cell::new(false),
            diagnostics: Diagnostics {
                profile: None,
                #[cfg(test)]
                retrieval: None,
                #[cfg(test)]
                repeat: &[],
                sync_kernel_costs: false,
                verify_costs: None,
                prefill_costs: None,
                submissions: None,
                host_costs: None,
                #[cfg(test)]
                mmq_repeats: 1,
                mmq_rows: Default::default(),
                q8_cost: None,
                #[cfg(test)]
                shared_groups: Default::default(),
                #[cfg(test)]
                prompt_audit: None,
            },
            #[cfg(test)]
            trace: RefCell::default(),
            policy: KernelPolicy {
                #[cfg(feature = "matrix-trial")]
                decode: Default::default(),
                delta_tails: None,
                scan: false,
                #[cfg(test)]
                scalar_attention: false,
                packed_kv: false,
                single_scores: false,
                wmma_scores: false,
                wide_experts: false,
                #[cfg(test)]
                adaptive_mmq: false,
                paired_mmq: false,
                split_mmq: false,
                indexed_mmq: false,
                prompt16: false,
                #[cfg(feature = "matrix-trial")]
                matrix: super::weights::quant::MatrixTrial::from_env()?,
                #[cfg(feature = "wmma-trial")]
                short_iq3: std::env::var_os("SPUD_BENCH_IQ3_TILE").is_some_and(|v| v == "256"),
                #[cfg(feature = "wmma-trial")]
                window_trial: super::weights::quant::WindowTrial::from_env(),
                #[cfg(all(test, feature = "replay"))]
                reuse_mmq: false,
                #[cfg(test)]
                shared_q8_prompt: true,
                cpu_experts: false,
                cpu_short_tiles: false,
                compact_routing: false,
                gpu_prompt_groups: false,
                reuse_prefill: None,
                gpu_prompt_softmax: false,
                early_stage: false,
                stage_triples: 8,
                host_gather: false,
                #[cfg(all(test, feature = "replay"))]
                trial: super::weights::quant::REFERENCE,
                fused_decode: false,
            },
            images: Vec::new(),
            counts: RefCell::default(),
            capture: std::cell::Cell::new(null_mut()),
            packed_iq: Default::default(),
            module,
            kernels,
            symbols: SymbolIndex::default(),
            allocations: vec![],
            dynamic_pool: None,
            bytes: 0,
            quant: None,
            verifying: false,
            window: None,
        })
    }
    pub(super) fn adaptive_mmq(&self) -> bool {
        #[cfg(test)]
        {
            self.policy.adaptive_mmq
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    pub fn sync_compute(&self) -> Result<()> {
        check(unsafe { hipStreamSynchronize(null_mut()) })
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { hipDeviceSynchronize() })
    }
    /// A single nonblocking query encourages the Windows driver to issue
    /// queued work. Correctness still relies on the subsequent blocking copy.
    pub fn query_stream(&self) -> Result<()> {
        match unsafe { hipStreamQuery(null_mut()) } {
            HIP_ERROR_NOT_READY => Ok(()),
            code => check(code),
        }
    }
}
unsafe extern "C" {
    fn hipStreamCreateWithFlags(stream: *mut Handle, flags: u32) -> i32;
    fn hipStreamDestroy(stream: Handle) -> i32;
    fn hipStreamSynchronize(stream: Handle) -> i32;
    fn hipStreamWaitEvent(stream: Handle, event: Handle, flags: u32) -> i32;
    fn hipEventCreateWithFlags(event: *mut Handle, flags: u32) -> i32;
    fn hipEventRecord(event: Handle, stream: Handle) -> i32;
    fn hipEventSynchronize(event: Handle) -> i32;
    fn hipEventQuery(event: Handle) -> i32;
    fn hipEventDestroy(event: Handle) -> i32;
    fn hipMemcpyAsync(
        dst: Handle,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: Handle,
    ) -> i32;
}

#[cfg(test)]
mod transfer_tests;

#[cfg(test)]
mod tests;
