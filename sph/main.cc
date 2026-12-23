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
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <GL/glew.h>
#include <GL/glut.h>

#include "opengl.hh"
#include "vector.hh"

using clock_type = std::chrono::high_resolution_clock;
using float_duration = std::chrono::duration<float>;
using vec2 = Vector<float,2>;

// Original code: https://github.com/cerrno/mueller-sph
constexpr const float kernel_radius = 16;
constexpr const float particle_mass = 65;
constexpr const float poly6 = 315.f/(65.f*float(M_PI)*std::pow(kernel_radius,9));
constexpr const float spiky_grad = -45.f/(float(M_PI)*std::pow(kernel_radius,6));
constexpr const float visc_laplacian = 45.f/(float(M_PI)*std::pow(kernel_radius,6));
constexpr const float gas_const = 2000.f;
constexpr const float rest_density = 1000.f;
constexpr const float visc_const = 250.f;
constexpr const vec2 G(0.f, 12000*-9.8f);

struct Particle {

    vec2 position;
    vec2 velocity;
    vec2 force;
    float density;
    float pressure;

    Particle() = default;
    inline explicit Particle(vec2 x): position(x) {}

};

std::vector<Particle> particles;

// the host copy changed, upload it again
bool particles_changed = true;
// frame limit for benchmarks (0 = no limit)
int max_frames = 0;
int frame_count = 0;
// number of particles from the command line (0 = default)
int requested_particles = 0;

void generate_particles_batch();

// add blocks of particles until the requested number is reached
void generate_particles() {
    generate_particles_batch();
    if (requested_particles > 0) {
        while (int(particles.size()) < requested_particles) { generate_particles_batch(); }
        particles.resize(requested_particles);
    }
    particles_changed = true;
    std::clog << "No. of particles: " << particles.size() << std::endl;
}

void generate_particles_batch() {
    std::random_device dev;
    std::default_random_engine prng(dev());
    float jitter = 1;
    std::uniform_real_distribution<float> dist_x(-jitter,jitter);
    std::uniform_real_distribution<float> dist_y(-jitter,jitter);
    int ni = 15;
    int nj = 40;
    float x0 = window_width*0.25f;
    float x1 = window_width*0.75f;
    float y0 = window_height*0.20f;
    float y1 = window_height*1.00f;
    float step = 1.5f*kernel_radius;
    for (float x=x0; x<x1; x+=step) {
        for (float y=y0; y<y1; y+=step) {
            particles.emplace_back(vec2{x+dist_x(prng),y+dist_y(prng)});
        }
    }
}

void compute_density_and_pressure() {
    const auto kernel_radius_squared = kernel_radius*kernel_radius;
    #pragma omp parallel for schedule(dynamic)
    for (auto& a : particles) {
        float sum = 0;
        for (auto& b : particles) {
            auto sd = square(b.position-a.position);
            if (sd < kernel_radius_squared) {
                sum += particle_mass*poly6*std::pow(kernel_radius_squared-sd, 3);
            }
        }
        a.density = sum;
        a.pressure = gas_const*(a.density - rest_density);
    }
}

void compute_forces() {
    #pragma omp parallel for schedule(dynamic)
    for (auto& a : particles) {
        vec2 pressure_force(0.f, 0.f);
        vec2 viscosity_force(0.f, 0.f);
        for (auto& b : particles) {
            if (&a == &b) { continue; }
            auto delta = b.position - a.position;
            auto r = length(delta);
            if (r < kernel_radius) {
                pressure_force += -unit(delta)*particle_mass*(a.pressure + b.pressure)
                    / (2.f * b.density)
                    * spiky_grad*std::pow(kernel_radius-r,2.f);
                viscosity_force += visc_const*particle_mass*(b.velocity - a.velocity)
                    / b.density * visc_laplacian*(kernel_radius-r);
            }
        }
        vec2 gravity_force = G * a.density;
        a.force = pressure_force + viscosity_force + gravity_force;
    }
}

void compute_positions() {
    const float time_step = 0.0008f;
    const float eps = kernel_radius;
    const float damping = -0.5f;
    #pragma omp parallel for
    for (auto& p : particles) {
        // forward Euler integration
        p.velocity += time_step*p.force/p.density;
        p.position += time_step*p.velocity;
        // enforce boundary conditions
        if (p.position(0)-eps < 0.0f) {
            p.velocity(0) *= damping;
            p.position(0) = eps;
        }
        if (p.position(0)+eps > window_width) {
            p.velocity(0) *= damping;
            p.position(0) = window_width-eps;
        }
        if (p.position(1)-eps < 0.0f) {
            p.velocity(1) *= damping;
            p.position(1) = eps;
        }
        if (p.position(1)+eps > window_height) {
            p.velocity(1) *= damping;
            p.position(1) = window_height-eps;
        }
    }
}


// must match Particle (32 bytes)
const std::string kernel_source = R"(
typedef struct {
    float2 position;
    float2 velocity;
    float2 force;
    float density;
    float pressure;
} Particle;

// the constants and GROUP_SIZE come from -D options

// particles are processed in tiles loaded to local memory
kernel void compute_density_and_pressure(global Particle* particles, const int n) {
    const int gid = get_global_id(0);
    const int lid = get_local_id(0);
    local float2 tile[GROUP_SIZE];
    const float kernel_radius_squared = KERNEL_RADIUS*KERNEL_RADIUS;
    const float2 pa = gid < n ? particles[gid].position : (float2)(0.f, 0.f);
    float sum = 0.f;
    for (int base=0; base<n; base+=GROUP_SIZE) {
        const int idx = base + lid;
        tile[lid] = idx < n ? particles[idx].position : (float2)(0.f, 0.f);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int count = min(GROUP_SIZE, n-base);
        for (int k=0; k<count; ++k) {
            const float2 delta = tile[k] - pa;
            const float sd = dot(delta, delta);
            if (sd < kernel_radius_squared) {
                const float x = kernel_radius_squared - sd;
                sum += PARTICLE_MASS*POLY6*x*x*x;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gid < n) {
        particles[gid].density = sum;
        particles[gid].pressure = GAS_CONST*(sum - REST_DENSITY);
    }
}

kernel void compute_forces(global Particle* particles, const int n) {
    const int gid = get_global_id(0);
    const int lid = get_local_id(0);
    local float2 tile_position[GROUP_SIZE];
    local float2 tile_velocity[GROUP_SIZE];
    local float2 tile_density_pressure[GROUP_SIZE];
    float2 pa = (float2)(0.f, 0.f), va = (float2)(0.f, 0.f);
    float pressure_a = 0.f, density_a = 0.f;
    if (gid < n) {
        pa = particles[gid].position;
        va = particles[gid].velocity;
        pressure_a = particles[gid].pressure;
        density_a = particles[gid].density;
    }
    float2 pressure_force = (float2)(0.f, 0.f);
    float2 viscosity_force = (float2)(0.f, 0.f);
    for (int base=0; base<n; base+=GROUP_SIZE) {
        const int idx = base + lid;
        if (idx < n) {
            tile_position[lid] = particles[idx].position;
            tile_velocity[lid] = particles[idx].velocity;
            tile_density_pressure[lid] = (float2)(particles[idx].density,
                                                  particles[idx].pressure);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int count = min(GROUP_SIZE, n-base);
        for (int k=0; k<count; ++k) {
            if (base + k == gid) { continue; }
            const float2 delta = tile_position[k] - pa;
            const float r = length(delta);
            if (r < KERNEL_RADIUS) {
                const float density_b = tile_density_pressure[k].x;
                const float pressure_b = tile_density_pressure[k].y;
                const float2 dir = r > 0.f ? delta/r : (float2)(0.f, 0.f);
                const float w = KERNEL_RADIUS - r;
                pressure_force += -dir*PARTICLE_MASS*(pressure_a + pressure_b)
                    / (2.f*density_b) * SPIKY_GRAD*w*w;
                viscosity_force += VISC_CONST*PARTICLE_MASS*(tile_velocity[k] - va)
                    / density_b * VISC_LAPLACIAN*w;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gid < n) {
        const float2 gravity_force = (float2)(GRAVITY_X, GRAVITY_Y) * density_a;
        particles[gid].force = pressure_force + viscosity_force + gravity_force;
    }
}

kernel void compute_positions(global Particle* particles, const int n,
                              const float window_width, const float window_height) {
    const int gid = get_global_id(0);
    if (gid >= n) { return; }
    const float time_step = 0.0008f;
    const float eps = KERNEL_RADIUS;
    const float damping = -0.5f;
    float2 position = particles[gid].position;
    float2 velocity = particles[gid].velocity;
    velocity += time_step*particles[gid].force/particles[gid].density;
    position += time_step*velocity;
    if (position.x - eps < 0.0f) { velocity.x *= damping; position.x = eps; }
    if (position.x + eps > window_width) { velocity.x *= damping; position.x = window_width-eps; }
    if (position.y - eps < 0.0f) { velocity.y *= damping; position.y = eps; }
    if (position.y + eps > window_height) { velocity.y *= damping; position.y = window_height-eps; }
    particles[gid].velocity = velocity;
    particles[gid].position = position;
}
)";

static_assert(sizeof(Particle) == 8*sizeof(float), "Particle layout differs from the device structure");

struct OpenCL {
    cl::Context context;
    cl::CommandQueue queue;
    cl::Program program;
    cl::Kernel density_kernel, forces_kernel, positions_kernel;
    cl::Buffer d_particles;
    size_t nparticles = 0;
    size_t group_size = 64;
    bool initialised = false;
};

OpenCL opencl;

std::string define(const char* name, float value) {
    std::stringstream tmp;
    tmp.precision(9);
    tmp << " -D" << name << '=' << std::scientific << value << 'f';
    return tmp.str();
}

void init_opencl() {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty()) {
        std::clog << "Unable to find OpenCL platforms" << std::endl;
        std::exit(1);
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
    cl_context_properties properties[] =
        { CL_CONTEXT_PLATFORM, (cl_context_properties)platform(), 0};
    opencl.context = cl::Context(device_type, properties);
    std::vector<cl::Device> devices = opencl.context.getInfo<CL_CONTEXT_DEVICES>();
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
    // lower the group size and rebuild if a kernel allows less than the device
    size_t limit = device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>();
    opencl.group_size = 64;
    opencl.queue = cl::CommandQueue(opencl.context, device);
    for (;;) {
        while (opencl.group_size > 1 && opencl.group_size > limit) { opencl.group_size /= 2; }
        std::stringstream options;
        options << "-DGROUP_SIZE=" << opencl.group_size;
        options << define("KERNEL_RADIUS", kernel_radius);
        options << define("PARTICLE_MASS", particle_mass);
        options << define("POLY6", poly6);
        options << define("SPIKY_GRAD", spiky_grad);
        options << define("VISC_LAPLACIAN", visc_laplacian);
        options << define("GAS_CONST", gas_const);
        options << define("REST_DENSITY", rest_density);
        options << define("VISC_CONST", visc_const);
        options << define("GRAVITY_X", G(0));
        options << define("GRAVITY_Y", G(1));
        opencl.program = cl::Program(opencl.context, kernel_source);
        try {
            opencl.program.build(devices, options.str().c_str());
        } catch (const cl::Error&) {
            for (const auto& d : devices) {
                std::clog << opencl.program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(d);
            }
            throw;
        }
        opencl.density_kernel = cl::Kernel(opencl.program, "compute_density_and_pressure");
        opencl.forces_kernel = cl::Kernel(opencl.program, "compute_forces");
        opencl.positions_kernel = cl::Kernel(opencl.program, "compute_positions");
        size_t kernel_limit = limit;
        for (cl::Kernel* k : {&opencl.density_kernel, &opencl.forces_kernel,
                              &opencl.positions_kernel}) {
            kernel_limit = std::min(kernel_limit,
                k->getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device));
        }
        if (opencl.group_size <= kernel_limit) { break; }
        limit = kernel_limit;
    }
    opencl.initialised = true;
}

void upload_particles() {
    const size_t n = particles.size();
    if (n != opencl.nparticles) {
        opencl.d_particles = cl::Buffer(opencl.context, CL_MEM_READ_WRITE,
                                        n*sizeof(Particle));
        opencl.nparticles = n;
    }
    opencl.queue.enqueueWriteBuffer(opencl.d_particles, CL_TRUE, 0,
                                    n*sizeof(Particle), particles.data());
    particles_changed = false;
}

void compute_density_and_pressure_gpu() {
    const int n = int(opencl.nparticles);
    auto& kernel = opencl.density_kernel;
    kernel.setArg(0, opencl.d_particles);
    kernel.setArg(1, n);
    const size_t gs = opencl.group_size;
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(((n + gs - 1)/gs)*gs), cl::NDRange(gs));
}

void compute_forces_gpu() {
    const int n = int(opencl.nparticles);
    auto& kernel = opencl.forces_kernel;
    kernel.setArg(0, opencl.d_particles);
    kernel.setArg(1, n);
    const size_t gs = opencl.group_size;
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(((n + gs - 1)/gs)*gs), cl::NDRange(gs));
}

void compute_positions_gpu() {
    const int n = int(opencl.nparticles);
    auto& kernel = opencl.positions_kernel;
    kernel.setArg(0, opencl.d_particles);
    kernel.setArg(1, n);
    kernel.setArg(2, float(window_width));
    kernel.setArg(3, float(window_height));
    const size_t gs = opencl.group_size;
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(((n + gs - 1)/gs)*gs), cl::NDRange(gs));
}

void on_display() {
    if (no_screen) { glBindFramebuffer(GL_FRAMEBUFFER,fbo); }
    glClear(GL_COLOR_BUFFER_BIT);
    glLoadIdentity();
    gluOrtho2D(0, window_width, 0, window_height);
    glColor4f(0.2f, 0.6f, 1.0f, 1);
    glBegin(GL_POINTS);
    for (const auto& particle : particles) {
        glVertex2f(particle.position(0), particle.position(1));
    }
    glEnd();
    glutSwapBuffers();
    if (no_screen) { glReadBuffer(GL_RENDERBUFFER); }
    recorder.record_frame();
    if (no_screen) { glBindFramebuffer(GL_FRAMEBUFFER,0); }
}

void on_idle_cpu() {
    if (particles.empty()) { generate_particles(); }
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    auto t0 = clock_type::now();
    compute_density_and_pressure();
    compute_forces();
    compute_positions();
    auto t1 = clock_type::now();
    auto dt = duration_cast<float_duration>(t1-t0).count();
    std::clog
        << std::setw(20) << dt
        << std::setw(20) << 1.f/dt
        << std::endl;
    if (max_frames > 0 && ++frame_count >= max_frames) { std::exit(0); }
	glutPostRedisplay();
}

void on_idle_gpu() {
    if (particles.empty()) { generate_particles(); }
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    try {
        if (!opencl.initialised) { init_opencl(); }
        if (particles_changed) { upload_particles(); }
        auto t0 = clock_type::now();
        compute_density_and_pressure_gpu();
        compute_forces_gpu();
        compute_positions_gpu();
        // the host needs the new positions for drawing
        opencl.queue.enqueueReadBuffer(opencl.d_particles, CL_TRUE, 0,
                                       particles.size()*sizeof(Particle), particles.data());
        auto t1 = clock_type::now();
        auto dt = duration_cast<float_duration>(t1-t0).count();
        std::clog
            << std::setw(20) << dt
            << std::setw(20) << 1.f/dt
            << std::endl;
    } catch (const cl::Error& err) {
        std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
        std::exit(1);
    }
    if (max_frames > 0 && ++frame_count >= max_frames) { std::exit(0); }
    glutPostRedisplay();
}

void on_keyboard(unsigned char c, int x, int y) {
    switch(c) {
        case ' ':
            generate_particles();
            break;
        case 'r':
        case 'R':
            particles.clear();
            generate_particles();
            break;
    }
}

void print_column_names() {
    std::clog << std::setw(20) << "Frame duration";
    std::clog << std::setw(20) << "Frames per second";
    std::clog << '\n';
}

int main(int argc, char* argv[]) {
    enum class Version { CPU, GPU };
    Version version = Version::CPU;
    // usage: sph [cpu|gpu] [no. of particles [no. of frames]]
    if (argc >= 2) {
        std::string str(argv[1]);
        for (auto& ch : str) { ch = std::tolower(ch); }
        if (str == "gpu") { version = Version::GPU; }
    }
    if (argc >= 3) { requested_particles = std::atoi(argv[2]); }
    if (argc >= 4) { max_frames = std::atoi(argv[3]); }
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_MULTISAMPLE);
	glutInitWindowSize(window_width, window_height);
	glutInit(&argc, argv);
	glutCreateWindow("SPH");
	glutDisplayFunc(on_display);
    glutReshapeFunc(on_reshape);
    switch (version) {
        case Version::CPU: glutIdleFunc(on_idle_cpu); break;
        case Version::GPU: glutIdleFunc(on_idle_gpu); break;
        default: return 1;
    }
	glutKeyboardFunc(on_keyboard);
    glewInit();
	init_opengl(kernel_radius);
    print_column_names();
	glutMainLoop();
    return 0;
}
