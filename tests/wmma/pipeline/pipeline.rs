// Only copied into a private benchmark build. The measured code object is
// embedded verbatim. Holding a Device and a module in the same worker keeps
// HIP resources local even in successive sessions of the same process.
use super::*;
use std::{cell::Cell, path::PathBuf};

unsafe extern "C" {
    fn hipModuleLoadData(module: *mut Handle, image: *const c_void) -> i32;
    fn hipModuleUnload(module: Handle) -> i32;
}

include!("chosen.rs");

pub(super) struct Experiment {
    pub handle: Handle,
    pub routed: Handle,
    pub down: Handle,
    mask: u8,
    trace: bool,
    seen: Cell<u32>,
    capture: Option<PathBuf>,
    layers: Cell<(usize, usize)>,
}

impl Drop for Experiment {
    fn drop(&mut self) {
        // Gpu::drop already drained submissions. Device drops after this field.
        for image in [self.down, self.routed, self.handle] {
            if !image.is_null() {
                unsafe { hipModuleUnload(image) };
            }
        }
    }
}

const QA: u8 = 1;
const ATTN: u8 = 2;
const SCAN: u8 = 4;
const CONV: u8 = 8;
const NORM: u8 = 16;
const HC: u8 = 32;
const I8: u8 = 64;
const DOWN: u8 = 128;

impl Experiment {
    pub fn load(dense: bool) -> Result<Self> {
        let mut this = Self {
            handle: null_mut(),
            routed: null_mut(),
            down: null_mut(),
            mask: 0,
            trace: false,
            seen: Cell::new(0),
            capture: None,
            layers: Cell::new((usize::MAX, 0)),
        };
        let Some(policy) = std::env::var_os("SPUD_PIPELINE") else {
            return Ok(this);
        };
        if dense || policy == "off" {
            return Ok(this);
        }
        for op in policy.to_str().context("non-UTF8 policy")?.split(',') {
            this.mask |= match op {
                "base" => 0,
                "q5" => QA,
                "gqa" => ATTN,
                "scan" => SCAN,
                "conv" => CONV,
                "norm" => NORM,
                "hc" => HC,
                "iq3" => I8,
                "down" => DOWN,
                _ => anyhow::bail!("unknown pipeline component {op}"),
            };
        }
        this.trace = std::env::var_os("SPUD_PIPELINE_TRACE").is_some_and(|s| s == "1");
        this.capture = std::env::var_os("SPUD_PIPELINE_CAPTURE").map(PathBuf::from);
        if let Some(dir) = &this.capture {
            ensure!(
                this.mask == 0 && dir.is_absolute() && dir.is_dir(),
                "capture requires a control run and a directory"
            );
        }
        let blob = include_bytes!(concat!(env!("OUT_DIR"), "/pipeline.hsaco"));
        check(unsafe { hipModuleLoadData(&mut this.handle, blob.as_ptr().cast()) })?;
        ensure!(!this.handle.is_null(), "missing pipeline module");
        let routed = include_bytes!(concat!(env!("OUT_DIR"), "/routed.hsaco"));
        check(unsafe { hipModuleLoadData(&mut this.routed, routed.as_ptr().cast()) })?;
        ensure!(!this.routed.is_null(), "missing routed module");
        let down = include_bytes!(concat!(env!("OUT_DIR"), "/hcdown.hsaco"));
        check(unsafe { hipModuleLoadData(&mut this.down, down.as_ptr().cast()) })?;
        ensure!(!this.down.is_null(), "missing HC down module");
        Ok(this)
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.mask != 0 || self.capture.is_some() || self.trace
    }

    // Every replacement is a specialization of an existing prompt launch.
    // The original arguments remain subject to KernelSpec::prepare.
    pub fn select(
        &self,
        name: &'static CStr,
        [x, y]: [usize; 2],
        threads: usize,
        args: &[Argument],
    ) -> Result<(&'static CStr, [usize; 2], u32)> {
        use Argument::{Buffer as P, U32 as U, U64 as L};
        let normal = (name, [x, y], 0);
        let (slot, marker) = match (name.to_bytes(), threads, args) {
            (b"mmq_q8", 128, [P(w), P(q), P(dst), U(8192), U(260), U(n), U(stride), P(0)])
                if self.mask & DOWN != 0
                    && (128..=895).contains(n)
                    && *stride == *n + 64
                    && x == 5
                    && y == n.div_ceil(64) as usize
                    && *w != 0
                    && *q != 0
                    && *dst != 0
                    && w % 4 == 0
                    && q % 16 == 0
                    && dst % 4 == 0 =>
            {
                ("hcdown", 4096)
            }
            (
                b"input_fast_10" | b"input_fast_12",
                128,
                [
                    P(_),
                    P(_),
                    P(_),
                    P(_),
                    U(2048),
                    U(512),
                    U(pairs),
                    U(tokens),
                    P(_),
                    P(_),
                ],
            ) if self.mask & I8 != 0
                && x == 8
                && y > 0
                && (128..=8192).contains(tokens)
                && *pairs > 0
                && *pairs <= 8 * tokens
                && (*pairs as usize) <= 64 * y =>
            {
                if name == c"input_fast_10" {
                    ("xxs", 1024)
                } else {
                    ("iq3s", 2048)
                }
            }
            (b"p16_q5" | b"p16_q5_full", 256, [P(_), P(_), P(_), U(r), U(k), U(n), U(0)])
                if self.mask & QA != 0
                    && (128..=8192).contains(n)
                    && matches!((*r, *k), (12288, 2048) | (2048, 4096))
                    && x * 64 == *r as usize
                    && y == n.div_ceil(512) as usize =>
            {
                let full = name == c"p16_q5_full";
                if full && n % 512 != 0 {
                    return Ok(normal);
                }
                match (*k, full) {
                    (2048, false) => ("q5_in", 1),
                    (2048, true) => ("q5_in_full", 2),
                    (_, false) => ("q5_out", 4),
                    (_, true) => ("q5_out_full", 8),
                }
            }
            (b"gqa8_tile_fast", 32, [P(q), P(kv), P(pos), U(first), U(dense), P(_)])
                if x == 2
                    && (128..=8192).contains(&y)
                    && *first != 0
                    && (*dense as usize)
                        == y.min(2051usize.saturating_sub(*first as usize - 1)) =>
            {
                if let Some(dir) = &self.capture {
                    self.capture_rows(
                        dir,
                        *first as usize - 1,
                        y,
                        *dense as usize,
                        [*q, *kv, *pos],
                    )?;
                }
                if self.mask & ATTN == 0 {
                    return Ok(normal);
                }
                if *dense == 0 {
                    ("sparse", 16)
                } else {
                    ("mixed", 32)
                }
            }
            (
                b"gdn_w12_scan_packed",
                256,
                [
                    P(_),
                    P(_),
                    P(_),
                    P(_),
                    P(_),
                    P(_),
                    P(_),
                    P(_),
                    L(128..=8192),
                ],
            ) if self.mask & SCAN != 0 && [x, y] == [32, 1] => ("scan", 64),
            (b"conv_tile_unit", 1024, [P(_), P(_), P(_), U(_), U(4096..=8192)])
                if self.mask & CONV != 0 && [x, y] == [64, 1] =>
            {
                ("conv", 128)
            }
            (
                b"norm_pack_prompt",
                256,
                [
                    P(_),
                    P(code),
                    P(values),
                    P(_),
                    P(_),
                    P(_),
                    U(2048),
                    U(1),
                    U(stride),
                ],
            ) if self.mask & NORM != 0
                && y == 1
                && (192..=959).contains(stride)
                && (*code == 0) == (*values == 0)
                && x == 4 * (*stride as usize - 64) =>
            {
                ("norm", 256)
            }
            (b"prompt_hc_q8", 256, [P(_), P(_), P(_), P(_), P(_), P(_), U(n)])
                if self.mask & HC != 0
                    && x == 128
                    && (128..=895).contains(n)
                    && y == n.div_ceil(128) as usize =>
            {
                ("hc", 512)
            }
            _ => return Ok(normal),
        };
        let Some(alt) = chosen(slot) else {
            return Ok(normal);
        };
        let grid = match alt.to_bytes() {
            _ if marker == 4096 => {
                let U(n) = args[5] else { return Ok(normal) };
                [260usize.div_ceil(HD_ROWS), (n as usize).div_ceil(HD_COLS)]
            }
            b"hcx_batch" | b"hcx_batch_cols" => [x, y.div_ceil(2)],
            b"normx_pair" => [x / 2, 1],
            b"normx_zip" => [x / 2, 1],
            b"normx_wave" => [(x / 4).div_ceil(2), 1],
            b"normx_quad" => [x / 4, 1],
            b"normx_reuse" => [4 * (x / 4).div_ceil(2), 1],
            _ => [x, y],
        };
        Ok((alt, grid, marker))
    }

    pub fn record(&self, name: &CStr, grid: [u32; 2], marker: u32, args: &[Argument]) {
        let seen = self.seen.get();
        if marker != 0 && (self.trace || seen & marker == 0) {
            self.seen.set(seen | marker);
            let scalar = |idx| match args.get(idx) {
                Some(Argument::U32(n)) => *n as u64,
                Some(Argument::U64(n)) => *n,
                _ => 0,
            };
            eprintln!(
                "pipeline launched {name:?} slot={marker} grid={}x{} u3={} u4={} u5={} u6={} u8={} u7={}",
                grid[0],
                grid[1],
                scalar(3),
                scalar(4),
                scalar(5),
                scalar(6),
                scalar(8),
                scalar(7)
            );
        }
    }

    // Diagnostic only. Capture three complete layers in two disjoint batches
    // from the independent development stream. Never read these files in speed runs.
    fn capture_rows(
        &self,
        dir: &std::path::Path,
        start: usize,
        rows: usize,
        dense: usize,
        ptr: [u64; 3],
    ) -> Result<()> {
        use std::io::Write;
        if rows != 8192 || dense != 0 || !matches!(start, 8192 | 65536) {
            return Ok(());
        }
        let (prev, count) = self.layers.get();
        let index = if prev == start { count } else { 0 };
        self.layers.set((start, index + 1));
        if !matches!(index, 0 | 4 | 9) {
            return Ok(());
        }
        let layer = index * 4 + 3;
        let prefix = format!("s{start}-n{rows}-l{layer}");
        for ((tag, bytes), address) in [
            ("query", rows * 8192 * 4),
            ("kv", (start + rows) * 1088),
            ("positions", (rows - dense) * 2052 * 4),
        ]
        .into_iter()
        .zip(ptr)
        {
            ensure!(address != 0, "null diagnostic source");
            let mut buffer = vec![0u8; bytes];
            check(unsafe {
                hipMemcpy(
                    buffer.as_mut_ptr().cast(),
                    address as *const c_void,
                    bytes,
                    2,
                )
            })?;
            std::fs::File::create_new(dir.join(format!("{prefix}-{tag}.bin")))?
                .write_all(&buffer)?;
        }
        eprintln!("pipeline recorded GQA Q8 {prefix}");
        Ok(())
    }
}
