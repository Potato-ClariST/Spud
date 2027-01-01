//! Fixed-input graph qualification on real target verifier dispatches.
//! No graph escapes this test or crosses a cache or placement change.
use super::*;
use crate::hip::graph::Stream;

enum Op {
    Upload(Span, usize),
    Kernel(&'static CStr, [usize; 2], usize, Vec<Argument>),
}

#[derive(Default)]
pub(super) struct Trace {
    bytes: Vec<u8>,
    ops: Vec<Op>,
}

impl Trace {
    pub(super) fn upload(&mut self, dst: Span) -> Result<()> {
        let offset = self.bytes.len().next_multiple_of(16);
        self.bytes.resize(offset + dst.size(), 0);
        dst.read(&mut self.bytes[offset..])?;
        self.ops.push(Op::Upload(dst, offset));
        Ok(())
    }

    pub(super) fn kernel(
        &mut self,
        name: &'static CStr,
        grid: [usize; 2],
        threads: usize,
        args: &[Argument],
    ) {
        self.ops
            .push(Op::Kernel(name, grid, threads, args.to_vec()));
    }
}

impl Gpu {
    pub(in crate::resident) fn record_window(&self) {
        assert!(self.trace.replace(Some(Trace::default())).is_none());
    }

    pub(in crate::resident) fn replay_window(
        &mut self,
        outputs: &[Span],
        width: usize,
    ) -> Result<()> {
        let mut trace = self.trace.take().context("missing verifier trace")?;
        self.sync()?;
        let snapshot = || -> Result<Vec<u8>> {
            let mut result = vec![];
            for out in outputs {
                let start = result.len();
                result.resize(start + out.size(), 0);
                out.read(&mut result[start..])?;
            }
            Ok(result)
        };
        let expected = snapshot()?;
        // Replay tokens and PLE input from the same device buffer on both
        // arms. The original destinations are overwritten between layers.
        let input = self.alloc(trace.bytes.len())?;
        input.upload(&trace.bytes)?;
        let stream = Stream::new()?;
        let count = trace.ops.len();
        let mut run = || -> Result<()> {
            for op in &mut trace.ops {
                match op {
                    Op::Upload(dst, offset) => {
                        let src = input.part(*offset, dst.size());
                        check(unsafe {
                            hipMemcpyAsync(dst.0, src.0, dst.size(), 3, stream.handle())
                        })?;
                    }
                    Op::Kernel(name, grid, threads, args) => {
                        self.grid_on(stream.handle(), name, "verify.graph", *grid, *threads, args)?
                    }
                }
            }
            Ok(())
        };
        run()?;
        stream.drain()?;
        ensure!(
            snapshot()? == expected,
            "direct verifier trace changed output"
        );
        let start = Instant::now();
        // SAFETY: the same Gpu owns every module and pointer. The test
        // keeps all owners and the old live state in place until teardown.
        let replay = unsafe { stream.capture(&mut run) }?;
        let capture = start.elapsed();
        let mut times = [vec![], vec![]];
        for pair in 0..12 {
            for side in [pair % 2, 1 - pair % 2] {
                let start = Instant::now();
                if side == 0 {
                    run()?
                } else {
                    replay.launch()?
                }
                stream.drain()?;
                if pair >= 3 {
                    times[side].push(start.elapsed().as_nanos());
                }
                if pair == 0 || pair == 11 {
                    ensure!(
                        snapshot()? == expected,
                        "graph verifier changed state or prediction"
                    );
                }
            }
        }
        eprintln!(
            "verify replay width={width} commands={count} setup_us={} samples_ns={times:?}",
            capture.as_micros()
        );
        Ok(())
    }
}
