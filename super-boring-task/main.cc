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

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

double bandwidth(int n, time_point t0, time_point t1) {
    using namespace std::chrono;
    const auto dt = duration_cast<microseconds>(t1-t0).count();
    if (dt == 0) { return 0; }
    return ((n+n+n)*sizeof(float)*1e-9)/(dt*1e-6);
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

// work-group size is limited by both the device and the kernel
size_t max_group_size(OpenCL& opencl, cl::Kernel& kernel) {
    size_t device_max = opencl.device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>();
    size_t kernel_max = kernel.getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(opencl.device);
    return std::min(device_max, kernel_max);
}

size_t mtv_group_size(OpenCL& opencl, cl::Kernel& kernel) {
    const size_t max_size = max_group_size(opencl, kernel);
    size_t size = 256;
    while (size > max_size) { size /= 2; }
    return size;
}

bool tile_fits(OpenCL& opencl, cl::Kernel& kernel, size_t tile) {
    const auto item_sizes = opencl.device.getInfo<CL_DEVICE_MAX_WORK_ITEM_SIZES>();
    const size_t local_mem = opencl.device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
    return tile*tile <= max_group_size(opencl, kernel)
        && tile <= item_sizes[0] && tile <= item_sizes[1]
        && 2*tile*tile*sizeof(float) <= local_mem;
}

void profile_vector_times_vector(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    auto b = random_vector<float>(n);
    Vector<float> result(n), expected_result(n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "vector_times_vector");
    auto t0 = clock_type::now();
    vector_times_vector(a, b, expected_result);
    auto t1 = clock_type::now();
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    opencl.queue.flush();
    auto t2 = clock_type::now();
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n), cl::NullRange);
    opencl.queue.flush();
    auto t3 = clock_type::now();
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();
    verify_vector(expected_result, result);
    print("vector-times-vector",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n+n+n, t0, t1), bandwidth(n+n+n, t2, t3)});
}

void profile_matrix_times_vector(int n, OpenCL& opencl) {
    auto a = random_matrix<float>(n,n);
    auto b = random_vector<float>(n);
    Vector<float> result(n), expected_result(n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "matrix_times_vector");
    auto t0 = clock_type::now();
    matrix_times_vector(a, b, expected_result);
    auto t1 = clock_type::now();
    cl::Buffer d_a = copy_to_device(opencl, a);
    cl::Buffer d_b = copy_to_device(opencl, b);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));
    // one work-group per row
    const size_t group_size = mtv_group_size(opencl, kernel);
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);
    kernel.setArg(4, cl::Local(group_size*sizeof(float)));
    opencl.queue.flush();
    auto t2 = clock_type::now();
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(size_t(n)*group_size),
                                      cl::NDRange(group_size));
    opencl.queue.finish();
    auto t3 = clock_type::now();
    copy_from_device(opencl, d_result, result);
    auto t4 = clock_type::now();
    verify_vector(expected_result, result, 1e-1f);
    print("matrix-times-vector",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n*n+n+n, t0, t1), bandwidth(n*n+n+n, t2, t3)});
}

void profile_matrix_times_matrix(int n, OpenCL& opencl) {
    auto a = random_matrix<float>(n,n);
    auto b = random_matrix<float>(n,n);
    Matrix<float> result(n,n), expected_result(n,n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "matrix_times_matrix");
    // use a smaller tile if 16x16 does not fit
    size_t tile = 16;
    cl::Program tile_program;
    while (tile > 1 && !tile_fits(opencl, kernel, tile)) {
        tile /= 2;
        tile_program = cl::Program(opencl.context,
                                   opencl.program.getInfo<CL_PROGRAM_SOURCE>());
        tile_program.build({opencl.device}, ("-DTILE=" + std::to_string(tile)).c_str());
        kernel = cl::Kernel(tile_program, "matrix_times_matrix");
    }
    auto t0 = clock_type::now();
    matrix_times_matrix(a, b, expected_result);
    auto t1 = clock_type::now();
    cl::Buffer d_a = copy_to_device(opencl, a);
    cl::Buffer d_b = copy_to_device(opencl, b);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);
    opencl.queue.flush();
    auto t2 = clock_type::now();
    const size_t padded = ((size_t(n) + tile - 1) / tile) * tile;
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(padded, padded),
                                      cl::NDRange(tile, tile));
    opencl.queue.finish();
    auto t3 = clock_type::now();
    copy_from_device(opencl, d_result, result);
    auto t4 = clock_type::now();
    verify_matrix(expected_result, result, 1e-2f);
    print("matrix-times-matrix",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n*n+n*n+n*n, t0, t1), bandwidth(n*n+n*n+n*n, t2, t3)});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_vector_times_vector(1024*1024*10, opencl);
    profile_matrix_times_vector(1024*10, opencl);
    profile_matrix_times_matrix(1024, opencl);
}

const std::string src = R"(
kernel void vector_times_vector(global float* a,
                                global float* b,
                                global float* result) {
    const int i = get_global_id(0);
    result[i] = a[i] * b[i];
}

kernel void matrix_times_vector(global const float* a,
                                global const float* b,
                                global float* result,
                                const int n,
                                local float* partial) {
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    global const float* a_row = a + (size_t)row*n;
    float sum = 0;
    for (int j=lid; j<n; j+=lsize) {
        sum += a_row[j]*b[j];
    }
    partial[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int offset=lsize/2; offset>0; offset/=2) {
        if (lid < offset) {
            partial[lid] += partial[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { result[row] = partial[0]; }
}

#ifndef TILE
#define TILE 16
#endif

kernel void matrix_times_matrix(global const float* a,
                                global const float* b,
                                global float* result,
                                const int n) {
    // tiles of A and B in local memory
    local float a_tile[TILE][TILE];
    local float b_tile[TILE][TILE];
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    float sum = 0;
    const int ntiles = (n + TILE - 1) / TILE;
    for (int t=0; t<ntiles; ++t) {
        const int a_col = t*TILE + lx;
        const int b_row = t*TILE + ly;
        a_tile[ly][lx] = (row < n && a_col < n) ? a[(size_t)row*n + a_col] : 0.f;
        b_tile[ly][lx] = (b_row < n && col < n) ? b[(size_t)b_row*n + col] : 0.f;
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k=0; k<TILE; ++k) {
            sum += a_tile[ly][k]*b_tile[k][lx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < n && col < n) { result[(size_t)row*n + col] = sum; }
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
