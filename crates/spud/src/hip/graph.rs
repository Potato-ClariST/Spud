//! Driver qualification only. Keep graphs scoped to one non-default stream.
use super::*;
type Handle = *mut c_void;

unsafe extern "C" {
    fn spud_capture_begin(stream: Handle) -> i32;
    fn spud_capture_end(stream: Handle, graph: *mut Handle) -> i32;
    fn spud_graph_instantiate(exec: *mut Handle, graph: Handle) -> i32;
    fn spud_graph_launch(exec: Handle, stream: Handle) -> i32;
    fn spud_graph_exec_destroy(exec: Handle) -> i32;
    fn spud_graph_destroy(graph: Handle) -> i32;
    fn hipStreamCreateWithFlags(stream: *mut Handle, flags: u32) -> i32;
    fn hipStreamSynchronize(stream: Handle) -> i32;
    fn hipStreamDestroy(stream: Handle) -> i32;
}

pub(crate) struct Stream(Handle);
struct Capture<'a>(&'a Stream, bool);
struct Graph(Handle);
pub(crate) struct Replay<'a>(&'a Stream, Handle);

impl Stream {
    pub(crate) fn new() -> Result<Self> {
        let mut stream = null_mut();
        check(unsafe { hipStreamCreateWithFlags(&mut stream, 1) })?;
        Ok(Self(stream))
    }

    pub(crate) fn handle(&self) -> Handle {
        self.0
    }

    pub(crate) fn drain(&self) -> Result<()> {
        check(unsafe { hipStreamSynchronize(self.0) })
    }

    /// The module and every captured buffer must outlive the replay.
    pub(crate) unsafe fn capture(&self, record: impl FnOnce() -> Result<()>) -> Result<Replay<'_>> {
        self.drain()?;
        check(unsafe { spud_capture_begin(self.0) }).context("begin capture")?;
        let mut active = Capture(self, true);
        record()?;
        let graph = active.end()?;
        let mut replay = Replay(self, null_mut());
        check(unsafe { spud_graph_instantiate(&mut replay.1, graph.0) }).context("instantiate")?;
        Ok(replay)
    }
}

impl Capture<'_> {
    fn end(&mut self) -> Result<Graph> {
        let mut graph = Graph(null_mut());
        self.1 = false;
        check(unsafe { spud_capture_end(self.0.0, &mut graph.0) }).context("end capture")?;
        ensure!(!graph.0.is_null(), "missing captured graph");
        Ok(graph)
    }
}

impl Replay<'_> {
    pub(crate) fn launch(&self) -> Result<()> {
        check(unsafe { spud_graph_launch(self.1, self.0.0) }).context("launch graph")
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.drain();
        unsafe {
            hipStreamDestroy(self.0);
        }
    }
}
impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if self.1 {
            let _ = self.end();
        }
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                spud_graph_destroy(self.0);
            }
        }
    }
}
impl Drop for Replay<'_> {
    fn drop(&mut self) {
        if !self.1.is_null() {
            let _ = self.0.drain();
            unsafe {
                spud_graph_exec_destroy(self.1);
            }
        }
    }
}
