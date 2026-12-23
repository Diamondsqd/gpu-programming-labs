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

#include <algorithm>
#include <cstdlib>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "color.hh"
#include "ray.hh"
#include "scene.hh"
#include "theora.hh"
#include "vector.hh"
#include "random.hh"

using uniform_distribution = std::uniform_real_distribution<float>;
using color = Color<float>;
using object_ptr = std::unique_ptr<Object>;
using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

vec trace(ray r, const Object_group& objects) {
    float factor = 1;
    const int max_depth = 50;
    int depth=0;
    for (; depth<max_depth; ++depth) {
        if (Hit hit = objects.hit(r, 1e-3f, std::numeric_limits<float>::max())) {
            r = ray(hit.point, hit.normal + random_in_unit_sphere()); // scatter
            factor *= 0.5f; // diffuse 50% of light, scatter the remaining
        } else {
            break;
        }
    }
    //if (depth == max_depth) { return vec{}; }
    // nothing was hit
    // represent sky as linear gradient in Y dimension
    float t = 0.5f*(unit(r.direction())(1) + 1.0f);
    return factor*((1.0f-t)*vec(1.0f, 1.0f, 1.0f) + t*vec(0.5f, 0.7f, 1.0f));
}

void print_column_names(const char* version) {
    std::cout << std::setw(20) << "Time step";
    std::cout << std::setw(20) << "No. of steps";
    std::cout << std::setw(20) << version << " time";
    std::cout << '\n';
}

void ray_tracing_cpu(int nx, int ny, int max_time_step) {
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    int nrays = 100;
    Pixel_matrix<float> pixels(nx,ny);
    thx::screen_recorder recorder("out.ogv", nx,ny);
    Object_group objects;
    objects.add(object_ptr(new Sphere(vec(0.f,0.f,-1.f),0.5f)));
    objects.add(object_ptr(new Sphere(vec(0.f,-1000.5f,-1.f),1000.f)));
    Camera camera;
    uniform_distribution distribution(0.f,1.f);
    float gamma = 2;
    print_column_names("OpenMP");
    duration total_time = duration::zero();
    for (int time_step=1; time_step<=max_time_step; ++time_step) {
        auto t0 = clock_type::now();
        #pragma omp parallel for collapse(2) schedule(dynamic,1)
        for (int j=0; j<ny; ++j) {
            for (int i=0; i<nx; ++i) {
                vec sum;
                for (int k=0; k<nrays; ++k) {
                    float u = (i + distribution(prng)) / nx;
                    float v = (j + distribution(prng)) / ny;
                    sum += trace(camera.make_ray(u,v),objects);
                }
                sum /= float(nrays); // antialiasing
                sum = pow(sum,1.f/gamma); // gamma correction
                pixels(i,j) = to_color(sum);
            }
        }
        auto t1 = clock_type::now();
        const auto dt = duration_cast<microseconds>(t1-t0);
        total_time += dt;
        std::clog
            << std::setw(20) << time_step
            << std::setw(20) << max_time_step
            << std::setw(20) << dt.count()
            << std::endl;
        std::ofstream out("out.ppm");
        out << pixels;
        recorder.record_frame(pixels);
        camera.move(vec{0.f,0.f,0.1f});
    }
    std::clog << "Ray-tracing time: " << duration_cast<seconds>(total_time).count()
        << "s" << std::endl;
    std::clog << "Movie time: " << max_time_step/60.f << "s" << std::endl;
}

const std::string kernel_source = R"(
// PCG random numbers, one state per work-item
inline uint next_random(uint* state) {
    uint x = *state;
    *state = x*747796405u + 2891336453u;
    uint w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (w >> 22u) ^ w;
}

inline float uniform01(uint* state) {
    return (next_random(state) >> 8) * (1.0f/16777216.0f);
}

inline float3 random_in_unit_sphere(uint* state) {
    float4 x;
    float square_x;
    do {
        x = (float4)(2.f*uniform01(state)-1.f, 2.f*uniform01(state)-1.f,
                     2.f*uniform01(state)-1.f, 2.f*uniform01(state)-1.f);
        square_x = dot(x, x);
    } while (square_x >= 1.f);
    return (float3)(2.f*(x.y*x.w + x.x*x.z),
                    2.f*(x.z*x.w - x.x*x.y),
                    x.x*x.x + x.w*x.w - x.y*x.y - x.z*x.z) / square_x;
}

// sphere = float4(center, radius)
inline bool hit_spheres(constant float4* spheres, int nspheres,
                        float3 origin, float3 direction,
                        float t_min, float t_max,
                        float3* point, float3* normal) {
    bool found = false;
    for (int s=0; s<nspheres; ++s) {
        const float3 center = spheres[s].xyz;
        const float radius = spheres[s].w;
        const float3 oc = origin - center;
        const float a = dot(direction, direction);
        const float b = dot(oc, direction);
        const float c = dot(oc, oc) - radius*radius;
        const float discriminant = b*b - a*c;
        if (discriminant > 0.f) {
            const float d = sqrt(discriminant);
            float t = (-b - d)/a;
            bool success = false;
            if (t_min < t && t < t_max) {
                success = true;
            } else {
                t = (-b + d)/a;
                if (t_min < t && t < t_max) { success = true; }
            }
            if (success) {
                found = true;
                t_max = t;
                *point = origin + t*direction;
                *normal = (*point - center) / radius;
            }
        }
    }
    return found;
}

inline float3 trace(constant float4* spheres, int nspheres,
                    float3 origin, float3 direction, uint* state) {
    float factor = 1.f;
    const int max_depth = 50;
    for (int depth=0; depth<max_depth; ++depth) {
        float3 point, normal;
        if (hit_spheres(spheres, nspheres, origin, direction, 1e-3f, FLT_MAX,
                        &point, &normal)) {
            origin = point;
            direction = normal + random_in_unit_sphere(state);
            factor *= 0.5f; // diffuse 50% of light, scatter the remaining
        } else {
            break;
        }
    }
    // the sky is a linear gradient in Y dimension
    const float t = 0.5f*(normalize(direction).y + 1.0f);
    return factor*((1.0f-t)*(float3)(1.0f, 1.0f, 1.0f) + t*(float3)(0.5f, 0.7f, 1.0f));
}

kernel void ray_tracing(constant float4* spheres,
                        const int nspheres,
                        const float4 camera_origin,
                        const float4 lower_left_corner,
                        const float4 horizontal,
                        const float4 vertical,
                        const int nx,
                        const int ny,
                        const int nrays,
                        const float gamma,
                        const uint seed,
                        global float* pixels) {
    const int id = get_global_id(0);
    if (id >= nx*ny) { return; }
    const int i = id % nx;
    const int j = id / nx;
    uint state = (uint)id*9781u + seed*6271u + 1u;
    next_random(&state);
    float3 sum = (float3)(0.f, 0.f, 0.f);
    for (int k=0; k<nrays; ++k) {
        const float u = (i + uniform01(&state)) / nx;
        const float v = (j + uniform01(&state)) / ny;
        const float3 direction = lower_left_corner.xyz + u*horizontal.xyz
                               + v*vertical.xyz - camera_origin.xyz;
        sum += trace(spheres, nspheres, camera_origin.xyz, direction, &state);
    }
    sum /= (float)nrays; // antialiasing
    sum = pow(sum, (float3)(1.f/gamma)); // gamma correction
    pixels[3*id + 0] = sum.x;
    pixels[3*id + 1] = sum.y;
    pixels[3*id + 2] = sum.z;
}
)";

inline cl_float4 to_float4(const vec& v, float w=0.f) {
    cl_float4 r;
    r.s[0] = v(0), r.s[1] = v(1), r.s[2] = v(2), r.s[3] = w;
    return r;
}

void ray_tracing_gpu(int nx, int ny, int max_time_step) {
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty()) {
        std::clog << "Unable to find OpenCL platforms" << std::endl;
        std::exit(1);
    }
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
    cl_context_properties properties[] =
        { CL_CONTEXT_PLATFORM, (cl_context_properties)platform(), 0};
    cl::Context context(device_type, properties);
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
    cl::Program program(context, kernel_source);
    try {
        program.build(devices);
    } catch (const cl::Error&) {
        for (const auto& d : devices) {
            std::clog << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(d);
        }
        throw;
    }
    cl::CommandQueue queue(context, device);
    cl::Kernel kernel(program, "ray_tracing");
    int nrays = 100;
    Pixel_matrix<float> pixels(nx,ny);
    thx::screen_recorder recorder("out.ogv", nx,ny);
    std::vector<Sphere> objects = {
        Sphere{vec(0.f,0.f,-1.f),0.5f},
        Sphere{vec(0.f,-1000.5f,-1.f),1000.f}
    };
    std::vector<cl_float4> spheres;
    for (const auto& s : objects) { spheres.push_back(to_float4(s.origin(), s.radius())); }
    Camera camera;
    float gamma = 2;
    cl::Buffer d_spheres(queue, spheres.begin(), spheres.end(), true);
    cl::Buffer d_pixels(context, CL_MEM_WRITE_ONLY,
                        size_t(nx)*size_t(ny)*3*sizeof(float));
    const size_t npixels = size_t(nx)*size_t(ny);
    // the kernel may allow a smaller group than the device
    size_t group_size = 64;
    {
        const size_t max_size = std::min(
            device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>(),
            kernel.getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device));
        while (group_size > 1 && group_size > max_size) { group_size /= 2; }
    }
    // pixels per kernel launch (RT_CHUNK)
    size_t chunk_size = 65536;
    if (const char* str = std::getenv("RT_CHUNK")) {
        if (std::atol(str) > 0) { chunk_size = size_t(std::atol(str)); }
    }
    chunk_size = ((chunk_size + group_size - 1) / group_size) * group_size;
    print_column_names("OpenCL");
    duration total_time = duration::zero();
    for (int time_step=1; time_step<=max_time_step; ++time_step) {
        auto t0 = clock_type::now();
        kernel.setArg(0, d_spheres);
        kernel.setArg(1, int(spheres.size()));
        kernel.setArg(2, to_float4(camera.origin()));
        kernel.setArg(3, to_float4(camera.lower_left_corner()));
        kernel.setArg(4, to_float4(camera.horizontal()));
        kernel.setArg(5, to_float4(camera.vertical()));
        kernel.setArg(6, nx);
        kernel.setArg(7, ny);
        kernel.setArg(8, nrays);
        kernel.setArg(9, gamma);
        kernel.setArg(10, cl_uint(time_step));
        kernel.setArg(11, d_pixels);
        // short launches: Windows resets the driver if a kernel runs longer than ~2 s (TDR)
        for (size_t offset=0; offset<npixels; offset+=chunk_size) {
            const size_t count = std::min(chunk_size, npixels - offset);
            const size_t padded = ((count + group_size - 1) / group_size) * group_size;
            queue.enqueueNDRangeKernel(kernel, cl::NDRange(offset),
                                       cl::NDRange(padded), cl::NDRange(group_size));
            queue.finish();
        }
        queue.enqueueReadBuffer(d_pixels, CL_TRUE, 0, npixels*3*sizeof(float),
                                &pixels[0]);
        auto t1 = clock_type::now();
        const auto dt = duration_cast<microseconds>(t1-t0);
        total_time += dt;
        std::clog
            << std::setw(20) << time_step
            << std::setw(20) << max_time_step
            << std::setw(20) << dt.count()
            << std::endl;
        std::ofstream out("out.ppm");
        out << pixels;
        recorder.record_frame(pixels);
        camera.move(vec{0.f,0.f,0.1f});
    }
    std::clog << "Ray-tracing time: " << duration_cast<seconds>(total_time).count()
        << "s" << std::endl;
    std::clog << "Movie time: " << max_time_step/60.f << "s" << std::endl;
}

int main(int argc, char* argv[]) {
    // usage: ray-tracing [cpu|gpu] [width height [no. of time steps]]
    enum class Version { CPU, GPU };
    Version version = Version::CPU;
    int nx = 600, ny = 400, max_time_step = 60;
    if (argc >= 2) {
        std::string str(argv[1]);
        for (auto& ch : str) { ch = std::tolower(ch); }
        if (str == "gpu") { version = Version::GPU; }
    }
    if (argc >= 4) { nx = std::atoi(argv[2]), ny = std::atoi(argv[3]); }
    if (argc >= 5) { max_time_step = std::atoi(argv[4]); }
    if (nx <= 0 || ny <= 0 || max_time_step <= 0) {
        std::cerr << "Bad arguments" << std::endl;
        return 1;
    }
    try {
        switch (version) {
            case Version::CPU: ray_tracing_cpu(nx, ny, max_time_step); break;
            case Version::GPU: ray_tracing_gpu(nx, ny, max_time_step); break;
            default: return 1;
        }
    } catch (const cl::Error& err) {
        std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }
    return 0;
}
