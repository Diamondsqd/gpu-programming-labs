#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.hpp>
#elif defined(__has_include)
#if __has_include(<CL/cl2.hpp>)
#include <CL/cl2.hpp>
#else
#include <CL/opencl.hpp>
#endif
#else
#include <CL/cl2.hpp>
#endif

#include <array>
#include <algorithm>
#include <initializer_list>
#include <cstdlib>
#include <type_traits>
#include <iterator>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "filter.hh"
#include "linear-algebra.hh"
#include "reduce-scan.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

double bandwidth(int n, time_point t0, time_point t1) {
    using namespace std::chrono;
    const auto dt = duration_cast<microseconds>(t1-t0).count();
    if (dt == 0) { return 0; }
    return ((n+n+n)*sizeof(float)*1e-9)/(dt*1e-6);
}

void print(const char* name, std::array<duration,5> dt) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i=0; i<5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
        std::cout << std::setw(20) << tmp.str();
    }
    std::cout << '\n';
}

void print_column_names() {
    std::cout << std::setw(19) << "function";
    std::cout << std::setw(20) << "OpenMP";
    std::cout << std::setw(20) << "OpenCL total";
    std::cout << std::setw(20) << "OpenCL copy-in";
    std::cout << std::setw(20) << "OpenCL kernel";
    std::cout << std::setw(20) << "OpenCL copy-out";
    std::cout << '\n';
}

struct OpenCL {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
};

// OPENCL_COPY=map: copy through mapped buffers instead of Write/ReadBuffer
inline bool use_map_copy() {
    const char* str = std::getenv("OPENCL_COPY");
    return str != nullptr && std::string(str) == "map";
}

template <class Container>
cl::Buffer copy_to_device(OpenCL& opencl, const Container& container) {
    using std::begin; using std::end;
    using T = typename std::remove_cv<typename std::remove_reference<
        decltype(*begin(container))>::type>::type;
    if (use_map_copy()) {
        return cl::Buffer(opencl.queue, begin(container), end(container), true);
    }
    const size_t bytes = size_t(end(container) - begin(container))*sizeof(T);
    cl::Buffer buffer(opencl.context, CL_MEM_READ_WRITE, bytes);
    opencl.queue.enqueueWriteBuffer(buffer, CL_TRUE, 0, bytes, &*begin(container));
    return buffer;
}

template <class Container>
void copy_from_device(OpenCL& opencl, cl::Buffer& buffer, Container& container) {
    using std::begin; using std::end;
    using T = typename std::remove_cv<typename std::remove_reference<
        decltype(*begin(container))>::type>::type;
    if (use_map_copy()) {
        cl::copy(opencl.queue, buffer, begin(container), end(container));
        return;
    }
    const size_t bytes = size_t(end(container) - begin(container))*sizeof(T);
    opencl.queue.enqueueReadBuffer(buffer, CL_TRUE, 0, bytes, &*begin(container));
}

// limits of the device and of the kernels
size_t group_size_for(OpenCL& opencl, std::initializer_list<cl::Kernel*> kernels) {
    size_t max_size = opencl.device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>();
    for (cl::Kernel* kernel : kernels) {
        max_size = std::min(max_size,
            kernel->getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(opencl.device));
    }
    const size_t local_mem = opencl.device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
    size_t size = 256;
    while (size > 1 && (size > max_size || size*sizeof(float) > local_mem)) { size /= 2; }
    return size;
}

// levels[k] holds the block sums of levels[k-1]
struct Scan_buffers {
    std::vector<size_t> sizes;
    std::vector<cl::Buffer> levels;
    cl::Buffer dummy;

    Scan_buffers(OpenCL& opencl, size_t n, size_t ls):
    dummy(opencl.context, CL_MEM_READ_WRITE, sizeof(int)) {
        sizes.push_back(n);
        while (sizes.back() > ls) { sizes.push_back((sizes.back() + ls - 1) / ls); }
        for (size_t size : sizes) {
            levels.emplace_back(opencl.context, CL_MEM_READ_WRITE, size*sizeof(int));
        }
    }
};

void enqueue_scan(OpenCL& opencl, cl::Kernel& scan_kernel, cl::Kernel& add_kernel,
                  cl::Buffer& d_in, Scan_buffers& buf, size_t ls) {
    const size_t nlevels = buf.sizes.size();
    // scan blocks, going up
    for (size_t k=0; k<nlevels; ++k) {
        const size_t ngroups = (buf.sizes[k] + ls - 1) / ls;
        scan_kernel.setArg(0, k == 0 ? d_in : buf.levels[k]);
        scan_kernel.setArg(1, buf.levels[k]);
        scan_kernel.setArg(2, k+1 < nlevels ? buf.levels[k+1] : buf.dummy);
        scan_kernel.setArg(3, int(buf.sizes[k]));
        scan_kernel.setArg(4, cl::Local(ls*sizeof(int)));
        opencl.queue.enqueueNDRangeKernel(scan_kernel, cl::NullRange,
                                          cl::NDRange(ngroups*ls), cl::NDRange(ls));
    }
    // add block sums, going down
    for (size_t k=nlevels-1; k-->0; ) {
        const size_t ngroups = (buf.sizes[k] + ls - 1) / ls;
        add_kernel.setArg(0, buf.levels[k]);
        add_kernel.setArg(1, buf.levels[k+1]);
        add_kernel.setArg(2, int(buf.sizes[k]));
        opencl.queue.enqueueNDRangeKernel(add_kernel, cl::NullRange,
                                          cl::NDRange(ngroups*ls), cl::NDRange(ls));
    }
}

void profile_filter(int n, OpenCL& opencl) {
    auto input = random_std_vector<float>(n);
    // expected_result: CPU, result: GPU
    std::vector<float> result, expected_result;
    expected_result.reserve(n);
    opencl.queue.flush();
    cl::Kernel mask_kernel(opencl.program, "filter_mask");
    cl::Kernel scan_kernel(opencl.program, "scan_inclusive");
    cl::Kernel add_kernel(opencl.program, "scan_add_offsets");
    cl::Kernel scatter_kernel(opencl.program, "filter_scatter");
    const size_t ls = group_size_for(opencl, {&mask_kernel, &scan_kernel, &add_kernel, &scatter_kernel});
    auto t0 = clock_type::now();
    filter(input, expected_result, [] (float x) { return x > 0; });
    auto t1 = clock_type::now();
    cl::Buffer d_input = copy_to_device(opencl, input);
    cl::Buffer d_mask(opencl.context, CL_MEM_READ_WRITE, size_t(n)*sizeof(int));
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, size_t(n)*sizeof(float));
    Scan_buffers scan_buf(opencl, n, ls);
    opencl.queue.flush();
    auto t2 = clock_type::now();
    const size_t global_size = ((size_t(n) + ls - 1) / ls) * ls;
    // map
    mask_kernel.setArg(0, d_input);
    mask_kernel.setArg(1, d_mask);
    mask_kernel.setArg(2, n);
    opencl.queue.enqueueNDRangeKernel(mask_kernel, cl::NullRange,
                                      cl::NDRange(global_size), cl::NDRange(ls));
    // scan
    enqueue_scan(opencl, scan_kernel, add_kernel, d_mask, scan_buf, ls);
    // scatter
    scatter_kernel.setArg(0, d_input);
    scatter_kernel.setArg(1, d_mask);
    scatter_kernel.setArg(2, scan_buf.levels[0]);
    scatter_kernel.setArg(3, d_result);
    scatter_kernel.setArg(4, n);
    opencl.queue.enqueueNDRangeKernel(scatter_kernel, cl::NullRange,
                                      cl::NDRange(global_size), cl::NDRange(ls));
    opencl.queue.finish();
    auto t3 = clock_type::now();
    // the last scan element is the number of selected elements
    int count = 0;
    opencl.queue.enqueueReadBuffer(scan_buf.levels[0], CL_TRUE,
                                   (size_t(n)-1)*sizeof(int), sizeof(int), &count);
    result.resize(count);
    if (count > 0) {
        opencl.queue.enqueueReadBuffer(d_result, CL_TRUE, 0, count*sizeof(float), result.data());
    }
    auto t4 = clock_type::now();
    verify_vector(expected_result, result);
    print("filter", {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_filter(1024*1024, opencl);
}

const std::string src = R"(
kernel void filter_mask(global const float* input,
                        global int* mask,
                        const int n) {
    const int gid = get_global_id(0);
    if (gid < n) { mask[gid] = input[gid] > 0.f ? 1 : 0; }
}

// scan of one block, the block sum goes to sums[]
kernel void scan_inclusive(global int* in,
                           global int* out,
                           global int* sums,
                           const int n,
                           local int* data) {
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    const int gid = get_global_id(0);
    data[lid] = (gid < n) ? in[gid] : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    int sum = data[lid];
    for (int offset=1; offset<lsize; offset*=2) {
        if (lid >= offset) {
            sum += data[lid - offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        data[lid] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gid < n) { out[gid] = sum; }
    if (lid == lsize-1) { sums[get_group_id(0)] = sum; }
}

kernel void scan_add_offsets(global int* data,
                             global const int* scanned_sums,
                             const int n) {
    const int gid = get_global_id(0);
    const int group = get_group_id(0);
    if (group > 0 && gid < n) {
        data[gid] += scanned_sums[group-1];
    }
}

kernel void filter_scatter(global const float* input,
                           global const int* mask,
                           global const int* positions,
                           global float* result,
                           const int n) {
    const int gid = get_global_id(0);
    if (gid < n && mask[gid]) {
        result[positions[gid] - 1] = input[gid];
    }
}
)";

int main() {
    try {
        // find OpenCL platforms
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platforms.empty()) {
            std::cerr << "Unable to find OpenCL platforms\n";
            return 1;
        }
        // first platform with a GPU, otherwise any device
        cl::Platform platform = platforms[0];
        cl_device_type device_type = CL_DEVICE_TYPE_GPU;
        {
            bool found = false;
            for (auto& p : platforms) {
                std::vector<cl::Device> tmp;
                try { p.getDevices(CL_DEVICE_TYPE_GPU, &tmp); } catch (const cl::Error&) {}
                if (!tmp.empty()) { platform = p; found = true; break; }
            }
            if (!found) { device_type = CL_DEVICE_TYPE_ALL; }
        }
        // OPENCL_PLATFORM and OPENCL_DEVICE select by a part of the name
        if (const char* wanted = std::getenv("OPENCL_PLATFORM")) {
            bool ok = false;
            for (auto& p : platforms) {
                if (p.getInfo<CL_PLATFORM_NAME>().find(wanted) != std::string::npos) {
                    platform = p; ok = true; break;
                }
            }
            if (!ok) {
                std::cerr << "No OpenCL platform matches OPENCL_PLATFORM=" << wanted << '\n';
                std::exit(1);
            }
            device_type = CL_DEVICE_TYPE_ALL;
        }
        std::clog << "Platform name: " << platform.getInfo<CL_PLATFORM_NAME>() << '\n';
        // create context
        cl_context_properties properties[] =
            { CL_CONTEXT_PLATFORM, (cl_context_properties)platform(), 0};
        cl::Context context(device_type, properties);
        // get all devices associated with the context
        std::vector<cl::Device> devices = context.getInfo<CL_CONTEXT_DEVICES>();
        cl::Device device = devices[0];
        if (const char* wanted = std::getenv("OPENCL_DEVICE")) {
            bool ok = false;
            for (auto& d : devices) {
                if (d.getInfo<CL_DEVICE_NAME>().find(wanted) != std::string::npos) {
                    device = d; ok = true; break;
                }
            }
            if (!ok) {
                std::cerr << "No OpenCL device matches OPENCL_DEVICE=" << wanted << '\n';
                std::exit(1);
            }
        }
        std::clog << "Device name: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
        cl::Program program(context, src);
        // compile the programme
        try {
            program.build(devices);
        } catch (const cl::Error& err) {
            for (const auto& device : devices) {
                std::string log = program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
                std::cerr << log;
            }
            throw;
        }
        cl::CommandQueue queue(context, device);
        OpenCL opencl{platform, device, context, program, queue};
        opencl_main(opencl);
    } catch (const cl::Error& err) {
        std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
        std::cerr << "Search cl.h file for error code (" << err.err()
            << ") to understand what it means:\n";
        std::cerr << "https://github.com/KhronosGroup/OpenCL-Headers/blob/master/CL/cl.h\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }
    return 0;
}
