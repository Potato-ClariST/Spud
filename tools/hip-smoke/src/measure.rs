//! Opt-in feasibility measurements. All timings include host-side completion.
use super::{
    DEVICE_TO_HOST, DeviceBuffer, Handle, Module, check, hipDeviceSynchronize, hipHostFree,
    hipHostMalloc, hipMemcpy, launch,
};
use std::{
    collections::HashSet,
    ffi::OsStr,
    fs::File,
    hint::black_box,
    os::windows::fs::{FileExt, MetadataExt, OpenOptionsExt},
    ptr::null_mut,
    time::Instant,
};

const MIB: usize = 1024 * 1024;
const STREAM: usize = 256 * MIB;
const PAGE: usize = 4096;
const READS: usize = 4096;
const READ_WARMUP: usize = 32;

struct Series {
    operation: &'static str,
    bytes: usize,
    warmup: usize,
    ns: Vec<u64>,
}

impl Series {
    fn collect(
        operation: &'static str,
        bytes: usize,
        warmup: usize,
        count: usize,
        mut action: impl FnMut(usize) -> Result<(), String>,
    ) -> Result<Self, String> {
        for i in 0..warmup {
            action(i)?;
        }
        let mut ns = Vec::with_capacity(count);
        for i in warmup..warmup + count {
            let start = Instant::now();
            action(i)?;
            let elapsed = start.elapsed().as_nanos() as u64;
            if elapsed == 0 {
                return Err(format!("{operation} completed below timer resolution"));
            }
            ns.push(elapsed);
        }
        Ok(Self {
            operation,
            bytes,
            warmup,
            ns,
        })
    }

    fn json(&self) -> String {
        let mut sorted = self.ns.clone();
        sorted.sort_unstable();
        let percentile = |p: usize| sorted[(p * sorted.len()).div_ceil(100) - 1];
        let median = percentile(50);
        // Decimal GB/s is bytes/ns. Copies within a memory domain count both
        // reads and writes, transfers across domains count the payload once.
        let gb_s = self.bytes as f64 / median as f64;
        format!(
            concat!(
                r#"{{"operation":"{}","bytes":{},"warmup":{},"median_gb_s":{:.6},"#,
                r#""p50_ns":{},"p95_ns":{},"p99_ns":{},"max_ns":{},"samples_ns":{:?}}}"#
            ),
            self.operation,
            self.bytes,
            self.warmup,
            gb_s,
            median,
            percentile(95),
            percentile(99),
            percentile(100),
            self.ns
        )
    }
}

struct Pinned(Handle);

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { hipHostFree(self.0) };
    }
}

fn gpu(module: &Module) -> Result<Vec<Series>, String> {
    const HOST_TO_DEVICE: i32 = 1;
    let function = module.function(c"stream_copy")?;
    let mut src = DeviceBuffer::new(STREAM)?;
    let mut dst = DeviceBuffer::new(STREAM)?;
    let mut host = null_mut();
    check("hipHostMalloc", unsafe {
        hipHostMalloc(&mut host, STREAM, 0)
    })?;
    let host = Pinned(host);
    let mut results = Vec::new();

    // Both device allocations and the pinned allocation are STREAM bytes.
    // Every transfer and kernel finishes before the CPU accesses the data.
    let transfer = |to, from, bytes, kind| unsafe {
        check("hipMemcpy", hipMemcpy(to, from, bytes, kind))?;
        check("hipDeviceSynchronize", hipDeviceSynchronize())
    };
    for bytes in [16 * 1024, 64 * MIB, STREAM] {
        let words = bytes / size_of::<u32>();
        let pattern = |i: usize| (i as u32).wrapping_mul(0x9e37_79b9) ^ bytes as u32;
        let ptr = host.0.cast::<u32>();
        for i in 0..words {
            unsafe { ptr.add(i).write(pattern(i)) };
        }
        if bytes == STREAM {
            transfer(src.0, host.0, bytes, HOST_TO_DEVICE)?;
            // Exactly 256 threads per block, each copying one uint4.
            const BLOCKS: u32 = (STREAM / (256 * 16)) as u32;
            let mut args = [(&raw mut dst.0).cast(), (&raw mut src.0).cast()];
            results.push(Series::collect(
                "vram_copy",
                2 * STREAM,
                5,
                51,
                |_| unsafe { launch(function, BLOCKS, 256, &mut args) },
            )?);
            unsafe { ptr.write_bytes(0, words) };
            transfer(host.0, dst.0, bytes, DEVICE_TO_HOST)?;
        } else {
            results.push(Series::collect("pinned_h2d", bytes, 5, 51, |_| {
                transfer(src.0, host.0, bytes, HOST_TO_DEVICE)
            })?);
            unsafe { ptr.write_bytes(0, words) };
            results.push(Series::collect("pinned_d2h", bytes, 5, 51, |_| {
                transfer(host.0, src.0, bytes, DEVICE_TO_HOST)
            })?);
        }
        let actual = unsafe { std::slice::from_raw_parts(ptr, words) };
        if let Some(i) = (0..words).find(|&i| actual[i] != pattern(i)) {
            return Err(format!("{bytes}-byte GPU round trip failed at word {i}"));
        }
    }
    Ok(results)
}

fn cpu() -> Result<Series, String> {
    let src: Vec<u32> = (0..(STREAM / 4) as u32).collect();
    let mut dst = vec![0; src.len()];
    let series = Series::collect("cpu_copy", 2 * STREAM, 3, 21, |_| {
        black_box(&mut dst).copy_from_slice(black_box(&src));
        Ok(())
    })?;
    if dst != src {
        return Err("CPU copy verification failed".into());
    }
    Ok(series)
}

pub(super) struct Storage {
    file: File,
    length: u64,
    offsets: Vec<u64>,
}

fn offsets(length: u64) -> Result<Vec<u64>, String> {
    if length < (64 * MIB) as u64 {
        return Err("Choose a local, fully allocated file of at least 64 MiB".into());
    }
    let mut seen = HashSet::new();
    let mut offsets = Vec::with_capacity(READ_WARMUP + READS);
    // xorshift64 with a fixed nonzero seed. Generate offsets outside the
    // timed region and never re-read a warm-up or measured page.
    let mut state = 0x5350_5544_u64;
    while offsets.len() < READ_WARMUP + READS {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let page = state % (length / PAGE as u64);
        if seen.insert(page) {
            offsets.push(page * PAGE as u64);
        }
    }
    Ok(offsets)
}

impl Storage {
    pub(super) fn open(path: &OsStr) -> Result<Self, String> {
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        const FILE_ATTRIBUTE_SPARSE_FILE: u32 = 0x200;
        const FILE_ATTRIBUTE_COMPRESSED: u32 = 0x800;
        let file = File::options()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
            .map_err(|e| format!("Opening unbuffered read-only input: {e}"))?;
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        if !metadata.is_file()
            || metadata.file_attributes() & (FILE_ATTRIBUTE_SPARSE_FILE | FILE_ATTRIBUTE_COMPRESSED)
                != 0
        {
            return Err("Choose an uncompressed, non-sparse regular file".into());
        }
        let length = metadata.len();
        Ok(Self {
            file,
            length,
            offsets: offsets(length)?,
        })
    }

    fn measure(&self) -> Result<Series, String> {
        #[repr(align(4096))]
        struct Page([u8; PAGE]);
        let mut page = Page([0; PAGE]);
        Series::collect("read_4k_qd1", PAGE, READ_WARMUP, READS, |i| {
            let n = self
                .file
                .seek_read(&mut page.0, self.offsets[i])
                .map_err(|e| format!("Unbuffered 4 KiB read failed: {e}"))?;
            if n != PAGE {
                return Err(format!("Short read: {n} of {PAGE} bytes"));
            }
            Ok(())
        })
    }
}

pub(super) fn run(module: &Module, name: &str, runtime: i32, file: Storage) -> Result<(), String> {
    let mut results = gpu(module)?;
    results.push(cpu()?);
    results.push(file.measure()?);
    let records = results
        .iter()
        .map(Series::json)
        .collect::<Vec<_>>()
        .join(",\n");
    // Only the device name is free text. Encode it without control characters.
    let name = name
        .replace(char::is_control, " ")
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    println!(
        concat!(
            r#"{{"schema":1,"gpu":"{}","arch":"gfx1201","wave":32,"hip":{},"#,
            r#""read_file_bytes":{},"measurements":[{}]}}"#
        ),
        name, runtime, file.length, records
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_are_distinct_aligned_and_ignore_partial_pages() {
        assert!(offsets((64 * MIB - 1) as u64).is_err());
        for length in [64 * MIB as u64, 21_760_487_616] {
            let pages = offsets(length).unwrap();
            assert_eq!(pages, offsets(length).unwrap());
            assert_eq!(
                pages.iter().collect::<HashSet<_>>().len(),
                READS + READ_WARMUP
            );
            assert!(pages.iter().all(|n| n % 4096 == 0 && n + 4096 <= length));
            assert!(pages.iter().any(|&n| n > length / 2));
        }
    }

    #[test]
    fn percentiles_use_nearest_rank_and_keep_sample_order() {
        let series = Series {
            operation: "test",
            bytes: 1000,
            warmup: 1,
            ns: (1..=100).rev().collect(),
        };
        let json = series.json();
        assert!(json.contains(r#""median_gb_s":20.000000"#));
        assert!(json.contains(r#""p50_ns":50,"p95_ns":95,"p99_ns":99,"max_ns":100"#));
        assert!(json.contains(r#""samples_ns":[100, 99, 98,"#));
    }

    #[test]
    fn aborts_on_failed_warmup_or_sample() {
        for failure in [0, 2] {
            let result = Series::collect("test", 1, 1, 4, |i| {
                if i == failure {
                    Err("failed".into())
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    Ok(())
                }
            });
            assert_eq!(result.err().as_deref(), Some("failed"));
        }
    }
}
