//! Private runtime adapter. The kernels and geometry policy are independent
//! of the benchmark wrapper, model family, and sequence of experiments.
use super::*;
use std::cell::Cell;

mod dispatch;
use dispatch::{Op, Rule, Shape};
include!("catalog.rs");

unsafe extern "C" {
    fn hipModuleLoadData(module: *mut Handle, image: *const c_void) -> i32;
    fn hipModuleUnload(module: Handle) -> i32;
}

pub(super) struct Shared {
    pub modules: [Handle; IMAGES.len()],
    enabled: u64,
    seen: Cell<u64>,
    trace: bool,
}

impl Gpu {
    pub(in crate::resident) fn shared_pair_enabled(&self) -> bool {
        self.policy.prompt16
            && self.shared.enabled != 0
            && RULES
                .iter()
                .enumerate()
                .any(|(i, r)| r.op == Op::D4Pair && self.shared.enabled & (1 << i) != 0)
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        for module in self.modules {
            if !module.is_null() {
                unsafe {
                    hipModuleUnload(module);
                }
            }
        }
    }
}

pub(super) struct Launch {
    index: usize,
    problem: Shape,
    pub name: &'static CStr,
    pub grid: [usize; 2],
    pub threads: usize,
}

impl Shared {
    pub fn load() -> Result<Self> {
        let mut shared = Self {
            modules: [null_mut(); IMAGES.len()],
            enabled: 0,
            seen: Cell::new(0),
            trace: std::env::var_os("SPUD_SHARED_TRACE").as_deref() == Some("1".as_ref()),
        };
        let flags = std::env::var("SPUD_SHARED").unwrap_or_default();
        if flags.is_empty() || flags == "off" {
            return Ok(shared);
        }
        for tag in flags.split(',') {
            ensure!(
                RULES.iter().any(|r| r.group == tag),
                "unknown shared kernel group {tag}"
            );
            for (i, r) in RULES.iter().enumerate().filter(|(_, r)| r.group == tag) {
                let handle = &mut shared.modules[r.image];
                if handle.is_null() {
                    let status =
                        unsafe { hipModuleLoadData(handle, IMAGES[r.image].as_ptr().cast()) };
                    if status != 0 || handle.is_null() {
                        *handle = null_mut();
                        eprintln!("shared fallback group={tag} load={status}");
                        continue;
                    }
                }
                shared.enabled |= 1 << i;
            }
        }
        Ok(shared)
    }

    #[inline]
    pub fn active(&self) -> bool {
        self.enabled != 0 || self.trace
    }

    pub fn choose(
        &self,
        name: &'static CStr,
        grid: [usize; 2],
        threads: usize,
        args: &[Argument],
    ) -> Option<Launch> {
        let problem = dispatch::classify(name, grid, threads, args)?;
        let mut remaining = self.enabled;
        while remaining != 0 {
            let index = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let rule = &RULES[index];
            if rule.accepts(problem) {
                return Some(Launch {
                    index,
                    problem,
                    name: rule.symbol,
                    grid: rule.grid(problem, grid),
                    threads: rule.threads,
                });
            }
        }
        if self.trace {
            eprintln!(
                "shared original {name:?} op={:?} k={} r={} t={}",
                problem.op, problem.k, problem.rows, problem.tokens
            );
        }
        None
    }

    pub fn record(&self, launch: &Launch) {
        let bit = 1 << launch.index;
        if self.trace || self.seen.get() & bit == 0 {
            self.seen.set(self.seen.get() | bit);
            let s = launch.problem;
            eprintln!(
                "shared launched {:?} rule={} group={} op={:?} k={} r={} t={} grid={}x{} threads={}",
                launch.name,
                launch.index,
                RULES[launch.index].group,
                s.op,
                s.k,
                s.rows,
                s.tokens,
                launch.grid[0],
                launch.grid[1],
                launch.threads
            );
        }
    }
}
