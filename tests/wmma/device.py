"""Minimal HIP module launcher for isolated measurements on Windows."""
import ctypes as ct
import os
from pathlib import Path
from time import perf_counter_ns
import numpy as np

P, I, U, N, F = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t, ct.c_float
PTR = ct.byref


class Device:
    def __init__(self, path):
        dll = Path(os.environ["ROCM_PATH"])/"bin"/"amdhip64_7.dll"
        self.lib = ct.CDLL(str(dll))
        self.lib.hipGetErrorString.restype = ct.c_char_p
        self.buffers = []
        self.call("hipInit", 0)
        self.call("hipSetDevice", 0)
        name = ct.create_string_buffer(256)
        self.call("hipDeviceGetName", name, 256, 0)
        self.name = name.value.decode()
        self.module = P()
        self.call("hipModuleLoad", PTR(self.module), os.fsencode(path))
        self.stream = P()
        self.call("hipStreamCreate", PTR(self.stream))
        self.start, self.stop = P(), P()
        for event in (self.start, self.stop):
            self.call("hipEventCreate", PTR(event))

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name}: {rc} {self.lib.hipGetErrorString(rc)}")

    def buf(self, size, data=None):
        p = P()
        size = int(size)
        self.call("hipMalloc", PTR(p), N(size+512))
        self.call("hipMemset", p, 0xa5, N(size+512))
        self.buffers.append((p, size))
        dest = P(p.value+256)
        if data is not None:
            assert data.flags.c_contiguous and data.nbytes == size
            self.call("hipMemcpy", dest, P(data.ctypes.data), N(size), 1)
        return dest

    def upload(self, data):
        return self.buf(data.nbytes, data)

    def download(self, p, shape, dtype=np.float32):
        out = np.empty(shape, dtype=dtype)
        self.call("hipMemcpy", P(out.ctypes.data), p, N(out.nbytes), 2)
        return out

    def check(self):
        self.call("hipDeviceSynchronize")
        for p, size in self.buffers:
            for addr in (p, P(p.value+256+size)):
                if not np.all(self.download(addr, 256, np.uint8) == 0xa5):
                    raise RuntimeError("device red zone overwritten")

    def clear(self):
        self.check()
        while self.buffers:
            self.call("hipFree", self.buffers.pop()[0])

    def kernel(self, name, grid, threads, *args):
        fn = P()
        self.call("hipModuleGetFunction", PTR(fn), self.module, name.encode())
        params = [x if isinstance(x, (P, U, I, F)) else U(x) for x in args]
        raw = (P * len(params))(*(ct.addressof(x) for x in params))
        blocks = I()
        self.call("hipModuleOccupancyMaxActiveBlocksPerMultiprocessor", PTR(blocks), fn, threads, N(0))

        def launch():
            # Keep the argument storage alive for the launch.
            if len(params) != len(raw):
                raise ValueError("bad parameter list")
            self.call("hipModuleLaunchKernel", fn, *grid, 1, threads, 1, 1, 0, self.stream, raw, P())

        launch.blocks_per_cu = blocks.value
        launch.name = name
        return launch

    def elapsed(self, jobs, count=1):
        ms = F()
        self.call("hipStreamSynchronize", self.stream)
        start = perf_counter_ns()
        self.call("hipEventRecord", self.start, self.stream)
        for _ in range(count):
            for launch in jobs:
                launch()
        self.call("hipEventRecord", self.stop, self.stream)
        self.call("hipEventSynchronize", self.stop)
        wall = (perf_counter_ns()-start)/1e3/count
        self.call("hipEventElapsedTime", PTR(ms), self.start, self.stop)
        return dict(event_us=ms.value*1000/count, host_us=wall)

    def close(self):
        self.clear()
        for event in (self.start, self.stop):
            self.call("hipEventDestroy", event)
        self.call("hipStreamDestroy", self.stream)
        self.call("hipModuleUnload", self.module)
