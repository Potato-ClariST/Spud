#include <hip/hip_runtime_api.h>
#include <cstring>

// Only these fields cross the FFI boundary. Both output arrays have 256 bytes.
extern "C" int spud_device_info(int device, char *name, char *arch, int *wave) {
    hipDeviceProp_t properties{};
    const auto status = hipGetDeviceProperties(&properties, device);
    if (status == hipSuccess) {
        static_assert(sizeof(properties.name) == 256);
        static_assert(sizeof(properties.gcnArchName) == 256);
        std::memcpy(name, properties.name, 256);
        std::memcpy(arch, properties.gcnArchName, 256);
        *wave = properties.warpSize;
    }
    return status;
}
