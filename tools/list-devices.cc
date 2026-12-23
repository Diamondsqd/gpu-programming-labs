// Lists OpenCL platforms and devices (a minimal replacement for clinfo, which is
// not available on Windows). Build: g++ -O2 list-devices.cc -lOpenCL -o list-devices
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <iostream>
#include <string>
#include <vector>

static std::string platform_info(cl_platform_id id, cl_platform_info what) {
    size_t size = 0;
    clGetPlatformInfo(id, what, 0, nullptr, &size);
    std::string str(size, '\0');
    clGetPlatformInfo(id, what, size, &str[0], nullptr);
    return str.c_str();
}

static std::string device_string(cl_device_id id, cl_device_info what) {
    size_t size = 0;
    clGetDeviceInfo(id, what, 0, nullptr, &size);
    std::string str(size, '\0');
    clGetDeviceInfo(id, what, size, &str[0], nullptr);
    return str.c_str();
}

template <class T>
static T device_value(cl_device_id id, cl_device_info what) {
    T value{};
    clGetDeviceInfo(id, what, sizeof(T), &value, nullptr);
    return value;
}

int main() {
    cl_uint nplatforms = 0;
    if (clGetPlatformIDs(0, nullptr, &nplatforms) != CL_SUCCESS || nplatforms == 0) {
        std::cout << "No OpenCL platforms found. Install the driver of your video card.\n";
        return 1;
    }
    std::vector<cl_platform_id> platforms(nplatforms);
    clGetPlatformIDs(nplatforms, platforms.data(), nullptr);
    for (cl_uint i=0; i<nplatforms; ++i) {
        std::cout << "Platform " << i << ": " << platform_info(platforms[i], CL_PLATFORM_NAME)
                  << " | " << platform_info(platforms[i], CL_PLATFORM_VENDOR)
                  << " | " << platform_info(platforms[i], CL_PLATFORM_VERSION) << '\n';
        cl_uint ndevices = 0;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 0, nullptr, &ndevices) != CL_SUCCESS
            || ndevices == 0) {
            std::cout << "  (no devices)\n";
            continue;
        }
        std::vector<cl_device_id> devices(ndevices);
        clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, ndevices, devices.data(), nullptr);
        for (cl_uint j=0; j<ndevices; ++j) {
            cl_device_id d = devices[j];
            const auto type = device_value<cl_device_type>(d, CL_DEVICE_TYPE);
            std::cout << "  Device " << j << ": " << device_string(d, CL_DEVICE_NAME) << '\n'
                << "    type: " << ((type & CL_DEVICE_TYPE_GPU) ? "GPU" :
                                    (type & CL_DEVICE_TYPE_CPU) ? "CPU" : "other") << '\n'
                << "    vendor: " << device_string(d, CL_DEVICE_VENDOR) << '\n'
                << "    version: " << device_string(d, CL_DEVICE_VERSION)
                << ", driver: " << device_string(d, CL_DRIVER_VERSION) << '\n'
                << "    compute units: " << device_value<cl_uint>(d, CL_DEVICE_MAX_COMPUTE_UNITS)
                << ", clock: " << device_value<cl_uint>(d, CL_DEVICE_MAX_CLOCK_FREQUENCY) << " MHz\n"
                << "    global memory: "
                << device_value<cl_ulong>(d, CL_DEVICE_GLOBAL_MEM_SIZE)/(1024*1024) << " MiB"
                << ", local memory: "
                << device_value<cl_ulong>(d, CL_DEVICE_LOCAL_MEM_SIZE)/1024 << " KiB\n"
                << "    max work-group size: "
                << device_value<size_t>(d, CL_DEVICE_MAX_WORK_GROUP_SIZE) << '\n';
        }
    }
    return 0;
}
