#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <dxgi1_4.h>
#include <hip/hip_runtime_api.h>
#include <cstring>
#include <intrin.h>
#include <atomic>
#include <mutex>
#include "ple.hpp"
#include <winioctl.h>

struct Readings {
    char name[256], arch[256];
    int wave, runtime;
    int driver, compute_units, mapped_host, max_threads;
    unsigned device_id, revision;
    unsigned long long display_driver;
    size_t hip_free, hip_total, dxgi_budget, dxgi_used, dxgi_shared_budget, dxgi_shared_used, host_free, host_total;
    size_t working_set, peak_working_set, private_bytes, peak_commit;
};

#define HIP(call) do { auto status = (call); if (status != hipSuccess) return int(status); } while (0)

extern "C" int spud_build_hip_version() { return HIP_VERSION; }
// The ordinal belongs to the process, HIP's current device to the calling
// thread. Serialize changes in selection policy, never kernel launches.
static std::atomic<int> selected{-1};
static std::mutex selection_lock;
static int last_request = -2;
static constexpr bool gfx1201(const char *name) {
    for (int i = 0; i < 7; ++i)
        if (name[i] != "gfx1201"[i]) return false;
    return name[7] == '\0' || name[7] == ':';
}
static_assert(gfx1201("gfx1201") && gfx1201("gfx1201:xnack-"));
static_assert(!gfx1201("gfx12010") && !gfx1201("gfx120"));
static int select_device(int requested,int &ordinal) {
    std::lock_guard<std::mutex> guard(selection_lock);
    if (requested < -1) return int(hipErrorInvalidDevice);
    if (requested != last_request) {
        int count=0;
        HIP(hipGetDeviceCount(&count));
        if (count<=0 || requested>=count) return int(hipErrorInvalidDevice);
        int choice=requested;
        if (choice==-1) {
            choice=0;
            for (int i=0;i<count;++i) {
                hipDeviceProp_t candidate{};
                HIP(hipGetDeviceProperties(&candidate,i));
                if (gfx1201(candidate.gcnArchName)) {
                    choice=i;
                    if (!candidate.integrated) break;
                }
            }
        }
        HIP(hipSetDevice(choice));
        selected.store(choice);
        last_request=requested;
        ordinal=choice;
    } else {
        ordinal=selected.load();
        HIP(hipSetDevice(ordinal));
    }
    return 0;
}
static int bind_device() {
    int ordinal=selected.load();
    if (ordinal<0) return select_device(-1,ordinal);
    return int(hipSetDevice(ordinal));
}
extern "C" int spud_bound_device() {
    int actual=-1;
    return hipGetDevice(&actual)==hipSuccess ? actual : -1;
}
extern "C" int spud_wall_clock_khz(int *khz) {
    if (int err=bind_device()) return err;
    return int(hipDeviceGetAttribute(khz, hipDeviceAttributeWallClockRate, spud_bound_device()));
}

// Published by normal device discovery. Console snapshots must never call HIP.
static std::atomic<unsigned long long> console_luid{0};
static std::atomic<unsigned> console_node{0};

extern "C" int spud_console_memory(unsigned long long *out) {
    const auto id = console_luid.load();
    if (!id) return -1;
    LUID luid{};
    std::memcpy(&luid, &id, sizeof(luid));
    IDXGIFactory4 *factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return -1;
    IDXGIAdapter3 *adapter = nullptr;
    HRESULT hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    factory->Release();
    if (FAILED(hr)) return -1;
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
    hr = adapter->QueryVideoMemoryInfo(console_node.load(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory);
    adapter->Release();
    if (FAILED(hr)) return -1;
    out[0] = memory.CurrentUsage;
    out[1] = memory.Budget;
    out[2] = id;
    return 0;
}

// List devices without changing the selected ordinal or initializing a context on each GPU.
extern "C" int spud_device_info(int ordinal, Readings *out) {
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, ordinal));
    std::memcpy(out->name, props.name, sizeof(out->name)-1);
    std::memcpy(out->arch, props.gcnArchName, sizeof(out->arch)-1);
    out->hip_total = props.totalGlobalMem;
    out->wave = props.warpSize;
    out->max_threads = props.maxThreadsPerBlock;
    return 0;
}

extern "C" int spud_readings(Readings *out, int requested) {
    int ordinal;
    if (int err=select_device(requested,ordinal)) return err;
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, ordinal));
    static_assert(sizeof(props.name)>=sizeof(out->name));
    static_assert(sizeof(props.gcnArchName)>=sizeof(out->arch));
    std::memcpy(out->name, props.name, sizeof(out->name)-1);
    std::memcpy(out->arch, props.gcnArchName, sizeof(out->arch)-1);
    out->name[sizeof(out->name)-1]=out->arch[sizeof(out->arch)-1]=0;
    out->wave = props.warpSize;
    HIP(hipDriverGetVersion(&out->driver));
    out->compute_units = props.multiProcessorCount;
    out->mapped_host = props.canMapHostMemory;
    out->max_threads = props.maxThreadsPerBlock;
    HIP(hipMemGetInfo(&out->hip_free, &out->hip_total));
    MEMORYSTATUSEX info{};
    info.dwLength = sizeof(info);
    if (!GlobalMemoryStatusEx(&info)) return -2;
    out->host_free = info.ullAvailPhys;
    out->host_total = info.ullTotalPhys;
    PROCESS_MEMORY_COUNTERS_EX pm{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pm), sizeof(pm))) return -6;
    out->working_set = pm.WorkingSetSize;
    out->peak_working_set = pm.PeakWorkingSetSize;
    out->private_bytes = pm.PrivateUsage;
    out->peak_commit = pm.PeakPagefileUsage;
    LUID luid{};
    unsigned mask = 0;
    HIP(hipDeviceGetLuid(reinterpret_cast<char *>(&luid), &mask, ordinal));
    // A linked adapter must identify exactly one node. HIP may return
    // zero on a non-linked single-node adapter (DXGI node zero).
    if (mask && (mask & (mask-1))) return -8;
    DWORD node=0;
    if (mask) BitScanForward(&node,mask);
    IDXGIFactory4 *factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return -3;
    IDXGIAdapter3 *adapter = nullptr;
    HRESULT hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    factory->Release();
    if (FAILED(hr)) return -4;
    DXGI_ADAPTER_DESC1 desc{};
    LARGE_INTEGER version{};
    if (FAILED(adapter->GetDesc1(&desc))) {
        adapter->Release();
        return -7;
    }
    // Compute-only adapters can lack the optional display version.
    // Their live local memory budget remains mandatory.
    if (FAILED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version))) version.QuadPart=0;
    out->display_driver = version.QuadPart;
    out->device_id = desc.DeviceId;
    out->revision = desc.Revision;
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    hr = adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
    DXGI_QUERY_VIDEO_MEMORY_INFO shared{};
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared))) {
        out->dxgi_shared_budget=shared.Budget;
        out->dxgi_shared_used=shared.CurrentUsage;
    }
    adapter->Release();
    if (FAILED(hr)) return -5;
    out->dxgi_budget = local.Budget;
    out->dxgi_used = local.CurrentUsage;
    unsigned long long id{};
    std::memcpy(&id, &luid, sizeof(luid));
    if (console_luid.load(std::memory_order_relaxed) != id) {
        console_node.store(node);
        console_luid.store(id);
    }
    return 0;
}

// Query the actual open file, including mount points and linked sidecars.
// Volume and sector identity remain available if the storage stack hides
// its optional device descriptor. Never return a file path to the caller.
struct Storage {
    unsigned long long volume;
    unsigned logical, physical, bus, queueing;
    char product[128], revision[64], serial[256];
};

extern "C" DWORD spud_storage(HANDLE file, Storage *out) {
    FILE_STORAGE_INFO geometry{};
    FILE_ID_INFO id{};
    if (!GetFileInformationByHandleEx(file, FileStorageInfo, &geometry, sizeof(geometry)) ||
        !GetFileInformationByHandleEx(file, FileIdInfo, &id, sizeof(id))) return GetLastError();
    out->volume = id.VolumeSerialNumber;
    out->logical = geometry.LogicalBytesPerSector;
    out->physical = geometry.PhysicalBytesPerSectorForPerformance;
    wchar_t path[1024];
    DWORD len = GetFinalPathNameByHandleW(file, path, 1024, VOLUME_NAME_GUID | FILE_NAME_OPENED);
    if (!len || len >= 1024) return 0;
    auto end = wcschr(path, L'}');
    if (!end || end[1] != L'\\') return 0;
    end[1] = 0;
    HANDLE volume = CreateFileW(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, 0, nullptr);
    if (volume == INVALID_HANDLE_VALUE) return 0;
    STORAGE_PROPERTY_QUERY query{};
    query.PropertyId = StorageDeviceProperty;
    query.QueryType = PropertyStandardQuery;
    alignas(STORAGE_DEVICE_DESCRIPTOR) char data[4096]{};
    DWORD size = 0;
    BOOL ok = DeviceIoControl(volume, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query),
                              data, sizeof(data), &size, nullptr);
    STORAGE_ADAPTER_DESCRIPTOR adapter{};
    DWORD got = 0;
    query.PropertyId = StorageAdapterProperty;
    if (DeviceIoControl(volume, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query),
            &adapter, sizeof(adapter), &got, nullptr) &&
            got >= offsetof(STORAGE_ADAPTER_DESCRIPTOR, CommandQueueing) + sizeof(adapter.CommandQueueing))
        out->queueing = adapter.CommandQueueing ? 2 : 1;
    CloseHandle(volume);
    if (!ok || size < sizeof(STORAGE_DEVICE_DESCRIPTOR) || size > sizeof(data)) return 0;
    auto device = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(data);
    out->bus = device->BusType;
    auto copy = [&](auto &dest, DWORD offset) {
        if (offset && offset < size) {
            size_t n = 0;
            while (n+1 < sizeof(dest) && offset+n < size && data[offset+n]) ++n;
            std::memcpy(dest, data+offset, n);
        }
    };
    copy(out->product, device->ProductIdOffset);
    copy(out->revision, device->ProductRevisionOffset);
    copy(out->serial, device->SerialNumberOffset);
    return 0;
}

// One limited staging buffer. All calls use the same default stream, with
// a blocking copy back before Rust can reuse or release either host slice.
struct Buffers {
    hipModule_t module;
    hipFunction_t project;
    void *matrix, *input, *output;
    hipModule_t vision, mmq, dense, quants;
};

static_assert(sizeof(Buffers) == 9 * sizeof(void*));
static_assert(offsetof(Buffers, module) == 0 * sizeof(void*));
static_assert(offsetof(Buffers, project) == 1 * sizeof(void*));
static_assert(offsetof(Buffers, matrix) == 2 * sizeof(void*));
static_assert(offsetof(Buffers, input) == 3 * sizeof(void*));
static_assert(offsetof(Buffers, output) == 4 * sizeof(void*));
static_assert(offsetof(Buffers, vision) == 5 * sizeof(void*));
static_assert(offsetof(Buffers, mmq) == 6 * sizeof(void*));
static_assert(offsetof(Buffers, dense) == 7 * sizeof(void*));
static_assert(offsetof(Buffers, quants) == 8 * sizeof(void*));
extern "C" int spud_open(Buffers *b, const void *image, const void *vision, const void *mmq, const void *dense,
                         const void *quants, int streaming) {
    if (int err=bind_device()) return err;
    HIP(hipModuleLoadData(&b->module, image));
    if (streaming != 1) HIP(hipModuleLoadData(&b->quants, quants));
    if (streaming == 2) {
        HIP(hipModuleLoadData(&b->dense, dense));
        HIP(hipModuleLoadData(&b->mmq, mmq));
        return 0;
    }
    if (!streaming) { HIP(hipModuleLoadData(&b->vision, vision)); HIP(hipModuleLoadData(&b->mmq,mmq)); return 0; }
    HIP(hipModuleGetFunction(&b->project, b->module, "project"));
    HIP(hipMalloc(&b->matrix, 8 << 20));
    HIP(hipMalloc(&b->input, 1 << 20));
    HIP(hipMalloc(&b->output, 1 << 20));
    return 0;
}

extern "C" void spud_close(Buffers *b) {
    if (b->output) (void) hipFree(b->output);
    if (b->input) (void) hipFree(b->input);
    if (b->matrix) (void) hipFree(b->matrix);
    if (b->quants) (void) hipModuleUnload(b->quants);
    if (b->dense) (void) hipModuleUnload(b->dense);
    if (b->mmq) (void) hipModuleUnload(b->mmq);
    if (b->vision) (void) hipModuleUnload(b->vision);
    if (b->module) (void) hipModuleUnload(b->module);
}

extern "C" int spud_project(Buffers *b, const void *matrix, const float *input,
                            float *output, unsigned rows, unsigned cols,
                            unsigned type, unsigned elements, unsigned bytes) {
    if (!b || !matrix || !input || !output || !b->project || !b->matrix || !b->input || !b->output ||
        !rows || !cols || !elements || !bytes || cols % elements != 0 ||
        rows > (1u << 20) / sizeof(float) || cols > (1u << 20) / sizeof(float) ||
        size_t(rows) * cols / elements > (8u << 20) / bytes) return int(hipErrorInvalidValue);
    HIP(hipMemcpy(b->matrix, matrix, size_t(rows) * cols / elements * bytes, hipMemcpyHostToDevice));
    HIP(hipMemcpy(b->input, input, cols * sizeof(float), hipMemcpyHostToDevice));
    void *args[] = {&b->matrix, &b->input, &b->output, &rows, &cols, &type, &elements, &bytes};
    HIP(hipModuleLaunchKernel(b->project, (rows+3)/4, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    HIP(hipMemcpy(output, b->output, rows * sizeof(float), hipMemcpyDeviceToHost));
    return 0;
}

// Keep HIP handle types and the capture-mode enum on the SDK side of the ABI.
extern "C" int spud_capture_begin(hipStream_t stream) {
    return int(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
}
extern "C" int spud_capture_end(hipStream_t stream, hipGraph_t *graph) {
    return int(hipStreamEndCapture(stream, graph));
}
extern "C" int spud_graph_instantiate(hipGraphExec_t *exec, hipGraph_t graph) {
    return int(hipGraphInstantiate(exec, graph, nullptr, nullptr, 0));
}
extern "C" int spud_graph_launch(hipGraphExec_t exec, hipStream_t stream) {
    return int(hipGraphLaunch(exec, stream));
}
extern "C" int spud_graph_exec_destroy(hipGraphExec_t exec) {
    return int(hipGraphExecDestroy(exec));
}
extern "C" int spud_graph_destroy(hipGraph_t graph) {
    return int(hipGraphDestroy(graph));
}
