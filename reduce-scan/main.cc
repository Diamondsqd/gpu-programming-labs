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

#include "linear-algebra.hh"
#include "reduce-scan.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

double bandwidth(size_t nelements, time_point t0, time_point t1) {
    using namespace std::chrono;
    const auto dt = duration_cast<microseconds>(t1-t0).count();
    if (dt == 0) { return 0; }
    return (nelements*sizeof(float)*1e-9)/(dt*1e-6);
}

void print(const char* name, std::array<duration,5> dt, std::array<double,2> bw) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i=0; i<5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
        std::cout << std::setw(20) << tmp.str();
    }
    for (size_t i=0; i<2; ++i) {
        std::stringstream tmp;
        tmp << bw[i] << "GB/s";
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
    std::cout << std::setw(20) << "OpenMP bandwidth";
    std::cout << std::setw(20) << "OpenCL bandwidth";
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

constexpr int reduce_elements_per_item = 8;

void verify_scalar(float expected, float actual, float rel_eps) {
    if (std::abs(expected - actual) > rel_eps*std::max(1.f, std::abs(expected))) {
        std::stringstream msg;
        msg << "Bad value: expected=" << expected << ", actual=" << actual;
        throw std::runtime_error(msg.str());
    }
}

void verify_vector_rel(const Vector<float>& expected, const Vector<float>& actual,
                       float rel_eps) {
    if (expected.size() != actual.size()) {
        throw std::runtime_error("Vector size does not match");
    }
    std::stringstream msg;
    int nerrors = 0;
    for (size_t i=0; i<expected.size(); ++i) {
        const float e = expected[i], a = actual[i];
        if (!(std::abs(e - a) <= rel_eps*std::max(1.f, std::abs(e)))) {
            if (++nerrors <= 10) {
                msg << "Bad vector value at " << i << ": "
                    << "expected(i)=" << e << ", actual(i)=" << a << '\n';
            }
        }
    }
    if (nerrors != 0) {
        msg << "Total number of bad values: " << nerrors;
        throw std::runtime_error(msg.str());
    }
}

void profile_reduce(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    float result = 0, expected_result = 0;
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "reduce");
    const size_t ls = group_size_for(opencl, {&kernel});
    const size_t per_group = ls*reduce_elements_per_item;
    auto t0 = clock_type::now();
    expected_result = reduce(a);
    auto t1 = clock_type::now();
    cl::Buffer d_a = copy_to_device(opencl, a);
    const size_t max_groups = (size_t(n) + per_group - 1) / per_group;
    cl::Buffer d_tmp[2] = {
        cl::Buffer(opencl.context, CL_MEM_READ_WRITE, max_groups*sizeof(float)),
        cl::Buffer(opencl.context, CL_MEM_READ_WRITE, max_groups*sizeof(float))
    };
    opencl.queue.flush();
    auto t2 = clock_type::now();
    // each pass reduces the partial sums of the previous one
    {
        cl::Buffer* in = &d_a;
        size_t count = n;
        int k = 0;
        while (true) {
            const size_t ngroups = std::max<size_t>(1, (count + per_group - 1) / per_group);
            cl::Buffer& out = d_tmp[k%2];
            kernel.setArg(0, *in);
            kernel.setArg(1, out);
            kernel.setArg(2, int(count));
            kernel.setArg(3, cl::Local(ls*sizeof(float)));
            opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                              cl::NDRange(ngroups*ls), cl::NDRange(ls));
            if (ngroups == 1) { break; }
            in = &out;
            count = ngroups;
            ++k;
        }
        opencl.queue.finish();
        auto t3 = clock_type::now();
        opencl.queue.enqueueReadBuffer(d_tmp[k%2], CL_TRUE, 0, sizeof(float), &result);
        auto t4 = clock_type::now();
        // the float sum on the CPU is not exact: relative tolerance
        verify_scalar(expected_result, result, 1e-4f);
        print("reduce",
              {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
              {bandwidth(n, t0, t1), bandwidth(n, t2, t3)});
    }
}

void profile_scan_inclusive(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    Vector<float> result(a), expected_result(a);
    opencl.queue.flush();
    cl::Kernel scan_kernel(opencl.program, "scan_inclusive");
    cl::Kernel add_kernel(opencl.program, "scan_add_offsets");
    const size_t ls = group_size_for(opencl, {&scan_kernel, &add_kernel});
    auto t0 = clock_type::now();
    scan_inclusive(expected_result);
    auto t1 = clock_type::now();
    cl::Buffer d_a = copy_to_device(opencl, a);
    // levels[k] holds the block sums of levels[k-1]
    std::vector<size_t> sizes{size_t(n)};
    while (sizes.back() > ls) { sizes.push_back((sizes.back() + ls - 1) / ls); }
    const size_t nlevels = sizes.size();
    std::vector<cl::Buffer> levels;
    levels.emplace_back(opencl.context, CL_MEM_READ_WRITE, sizes[0]*sizeof(float));
    for (size_t k=1; k<nlevels; ++k) {
        levels.emplace_back(opencl.context, CL_MEM_READ_WRITE, sizes[k]*sizeof(float));
    }
    cl::Buffer d_dummy(opencl.context, CL_MEM_READ_WRITE, sizeof(float));
    opencl.queue.flush();
    auto t2 = clock_type::now();
    // scan blocks, going up
    for (size_t k=0; k<nlevels; ++k) {
        const size_t ngroups = (sizes[k] + ls - 1) / ls;
        scan_kernel.setArg(0, k == 0 ? d_a : levels[k]);
        scan_kernel.setArg(1, levels[k]);
        scan_kernel.setArg(2, k+1 < nlevels ? levels[k+1] : d_dummy);
        scan_kernel.setArg(3, int(sizes[k]));
        scan_kernel.setArg(4, cl::Local(ls*sizeof(float)));
        opencl.queue.enqueueNDRangeKernel(scan_kernel, cl::NullRange,
                                          cl::NDRange(ngroups*ls), cl::NDRange(ls));
    }
    // add block sums, going down
    for (size_t k=nlevels-1; k-->0; ) {
        const size_t ngroups = (sizes[k] + ls - 1) / ls;
        add_kernel.setArg(0, levels[k]);
        add_kernel.setArg(1, levels[k+1]);
        add_kernel.setArg(2, int(sizes[k]));
        opencl.queue.enqueueNDRangeKernel(add_kernel, cl::NullRange,
                                          cl::NDRange(ngroups*ls), cl::NDRange(ls));
    }
    opencl.queue.finish();
    auto t3 = clock_type::now();
    copy_from_device(opencl, levels[0], result);
    auto t4 = clock_type::now();
    // the sequential float scan is not exact: relative tolerance
    verify_vector_rel(expected_result, result, 5e-4f);
    print("scan-inclusive",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(2*size_t(n), t0, t1), bandwidth(2*size_t(n), t2, t3)});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_reduce(1024*1024*10, opencl);
    profile_scan_inclusive(1024*1024*10, opencl);
}

const std::string src = R"(
kernel void reduce(global const float* in,
                   global float* out,
                   const int n,
                   local float* data) {
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    float sum = 0;
    for (int i=get_global_id(0); i<n; i+=get_global_size(0)) {
        sum += in[i];
    }
    data[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int offset=lsize/2; offset>0; offset/=2) {
        if (lid < offset) {
            data[lid] += data[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { out[get_group_id(0)] = data[0]; }
}

// scan of one block, the block sum goes to sums[]
kernel void scan_inclusive(global float* in,
                           global float* out,
                           global float* sums,
                           const int n,
                           local float* data) {
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    const int gid = get_global_id(0);
    data[lid] = (gid < n) ? in[gid] : 0.f;
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = data[lid];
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

kernel void scan_add_offsets(global float* data,
                             global const float* scanned_sums,
                             const int n) {
    const int gid = get_global_id(0);
    const int group = get_group_id(0);
    if (group > 0 && gid < n) {
        data[gid] += scanned_sums[group-1];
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
