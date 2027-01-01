// Windows unbuffered, overlapped reads from the checked sidecar handle.
// OVERLAPPEDs and their page-aligned destinations must survive even a failed batch.
#include <new>
// A token batch needs at most 16 pages. Prompt batches split many tokens'
// pages across several readers, each on its own thread.
constexpr unsigned SPUD_PAGE_BATCH = 256;
struct PageReads {
    HANDLE file = INVALID_HANDLE_VALUE;
    BYTE *pages = nullptr;
    OVERLAPPED ops[SPUD_PAGE_BATCH]{};
    unsigned issued = 0;
    unsigned capacity = 0;
    HANDLE port = nullptr;
    DWORD fatal = ERROR_SUCCESS;
    unsigned submitted = 0;

    // A missing packet is a port failure, not a completed read. Stop
    // submitting permanently. Never release storage still owned by the OS.
    DWORD abandon(DWORD error) {
        fatal = error ? error : ERROR_INVALID_HANDLE;
        if (file != INVALID_HANDLE_VALUE) CancelIoEx(file, nullptr);
        const ULONGLONG until = GetTickCount64()+2000;
        do {
            unsigned i=0;
            while (i<submitted && HasOverlappedIoCompleted(&ops[i])) ++i;
            if (i==submitted) {issued=0; break;}
            Sleep(1);
        } while (GetTickCount64()<until);
        return fatal;
    }

    DWORD retire() {
        DWORD bytes;
        ULONG_PTR key;
        OVERLAPPED *completed = nullptr;
        BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &completed, 30000);
        if (!completed) return abandon(GetLastError());
        --issued;
        if (!ok) return GetLastError();
        return bytes == 4096 ? ERROR_SUCCESS : ERROR_HANDLE_EOF;
    }

    DWORD drain() {
        DWORD error = 0;
        while (issued && !fatal) {
            DWORD status = retire();
            if (status) error = status;
        }
        return fatal ? fatal : error;
    }
    ~PageReads() {
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        if (port) CloseHandle(port);
        if (pages) VirtualFree(pages, 0, MEM_RELEASE);
    }
};

#ifndef SPUD_TEST
extern "C" DWORD spud_pages_open(HANDLE original, unsigned capacity, PageReads **out) {
    if (!capacity || capacity>SPUD_PAGE_BATCH) return ERROR_INVALID_PARAMETER;
    auto *r = *out = new(std::nothrow) PageReads;
    if (!r) return ERROR_NOT_ENOUGH_MEMORY;
    r->capacity=capacity;
    r->file = ReOpenFile(original, GENERIC_READ, FILE_SHARE_READ,
                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
    if (r->file == INVALID_HANDLE_VALUE) return GetLastError();
    FILE_STORAGE_INFO storage{};
    if (!GetFileInformationByHandleEx(r->file, FileStorageInfo, &storage, sizeof(storage)))
        return GetLastError();
    if (!storage.LogicalBytesPerSector || 4096 % storage.LogicalBytesPerSector ||
        storage.PhysicalBytesPerSectorForPerformance > 4096) return ERROR_NOT_SUPPORTED;
    r->pages = static_cast<BYTE *>(VirtualAlloc(nullptr, capacity*4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!r->pages) return GetLastError();
    r->port = CreateIoCompletionPort(r->file, nullptr, 0, 64);
    if (!r->port) return GetLastError();
    if (!SetFileCompletionNotificationModes(r->file, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS))
        return GetLastError();
    return 0;
}

extern "C" DWORD spud_pages_begin(PageReads *r, const unsigned *indices, unsigned count, unsigned depth) {
    if (r->fatal) return r->fatal;
    if (!depth || depth > SPUD_PAGE_BATCH || count > r->capacity || r->issued)
        return ERROR_INVALID_PARAMETER;
    r->submitted=0;
    for (unsigned i = 0; i < count; ++i) {
        // Each request retains its original destination until Rust consumes
        // the whole batch, even when the SSD queue is narrower than a row.
        // Only pending operations consume credits or enqueue packets.
        if (r->issued == depth) {
            if (DWORD error = r->retire()) return error;
        }
        auto &op = r->ops[i];
        op = {};
        op.Offset = indices[i] << 12;
        op.OffsetHigh = indices[i] >> 20;
        DWORD bytes=0;
        if (ReadFile(r->file,r->pages+i*4096,4096,&bytes,&op)) {
            if (bytes!=4096) return ERROR_HANDLE_EOF;
        } else {
            DWORD code=GetLastError();
            if (code!=ERROR_IO_PENDING) return code;
            ++r->issued;
        }
        r->submitted=i+1;
    }
    return 0;
}

extern "C" unsigned spud_physical_cores() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (!bytes) return 0;
    auto *info = new(std::nothrow) BYTE[bytes];
    if (!info) return 0;
    using Record = PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    unsigned n = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<Record>(info), &bytes)) {
        for (DWORD i = 0; i < bytes;) {
            auto *entry = reinterpret_cast<Record>(info + i);
            if (!entry->Size || entry->Size > bytes-i) { n = 0; break; }
            n += entry->Relationship == RelationProcessorCore;
            i += entry->Size;
        }
    }
    delete[] info;
    return n;
}

extern "C" DWORD spud_pages_end(PageReads *r, const BYTE **pages) {
    *pages = r->pages;
    return r->drain();
}
extern "C" void spud_pages_close(PageReads *r) {
    if (!r) return;
    r->drain();
    if (!r->issued) {delete r; return;}
    // A broken driver still owns the OVERLAPPEDs. Quarantine this allocation
    // until process exit instead of freeing in-flight DMA destinations.
    if (r->file != INVALID_HANDLE_VALUE) CloseHandle(r->file);
    if (r->port) CloseHandle(r->port);
}

#else
extern "C" DWORD spud_pages_failed_port_test() {
    PageReads r;
    r.issued=1;  // missing port and no live OS-owned buffers
    DWORD error=r.drain();
    return error && r.drain()==error && !r.issued ? 0 : ERROR_INVALID_DATA;
}
#endif
