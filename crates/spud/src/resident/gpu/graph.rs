//! Single-stream capture. Capturing does not execute the kernels. All graph
//! launches use the normal compute stream, including the first one.
use super::*;
unsafe extern "C" {
    fn hipStreamBeginCapture(stream: Handle, mode: i32) -> i32;
    fn hipStreamEndCapture(stream: Handle, graph: *mut Handle) -> i32;
    fn hipGraphInstantiate(
        exec: *mut Handle,
        graph: Handle,
        error: *mut Handle,
        log: *mut u8,
        bytes: usize,
    ) -> i32;
    fn hipGraphDestroy(graph: Handle) -> i32;
    fn hipGraphExecDestroy(exec: Handle) -> i32;
    fn hipGraphLaunch(exec: Handle, stream: Handle) -> i32;
}
pub(super) struct CaptureStream(Handle);
impl Drop for CaptureStream {
    fn drop(&mut self) {
        unsafe {
            hipStreamDestroy(self.0);
        }
    }
}
pub(in crate::resident) struct Graph(Handle);
impl Gpu {
    pub fn capturing(&self) -> bool {
        !self.capture.get().is_null()
    }
    pub fn capture(&self, f: impl FnOnce() -> Result<()>) -> Result<Graph> {
        ensure!(!self.capturing() && !self.diagnostics.sync_kernel_costs);
        let mut stream = null_mut();
        // The temporary stream is non-blocking so it cannot synchronize the legacy stream.
        unsafe {
            check(hipStreamCreateWithFlags(&mut stream, 1))?;
        }
        let stream = CaptureStream(stream);
        unsafe {
            check(hipStreamBeginCapture(stream.0, 1))?;
        }
        self.capture.set(stream.0);
        let result = f();
        self.capture.set(null_mut());
        let mut graph = null_mut();
        let status = unsafe { hipStreamEndCapture(stream.0, &mut graph) };
        let mut exec = null_mut();
        let finish = result.and_then(|_| check(status)).and_then(|_| unsafe {
            check(hipGraphInstantiate(
                &mut exec,
                graph,
                null_mut(),
                null_mut(),
                0,
            ))
        });
        if !graph.is_null() {
            unsafe {
                hipGraphDestroy(graph);
            }
        }
        finish?;
        Ok(Graph(exec))
    }
}
impl Graph {
    pub fn run(&self, g: &Gpu, pos: usize) -> Result<()> {
        g.launch(c"set_decode_position", 1, 32, &mut [(pos as u32).into()])?;
        unsafe { check(hipGraphLaunch(self.0, null_mut())) }
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            hipStreamSynchronize(null_mut());
            hipGraphExecDestroy(self.0);
        }
    }
}
