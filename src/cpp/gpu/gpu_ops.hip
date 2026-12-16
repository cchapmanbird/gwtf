// GPU backend (HIP; builds on NVIDIA through the shim in gpu_runtime.hpp).
// One thread per task (see ops.hpp); kernels are launched on the
// stream handed over from Python (CuPy's current stream), so they order
// correctly with surrounding CuPy work without extra synchronisation.
#include "gwtf/api.hpp"
#include "gwtf/gpu_runtime.hpp"
#include "gwtf/ops.hpp"

#include <type_traits>

namespace gwtf {
namespace backend {

namespace {

template <class Body>
__global__ void task_kernel(Body body, int64_t n)
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        body(i);
}

constexpr int threads_per_block = 128;

#if defined(GWTF_HIP)
// HIP's second __launch_bounds__ argument has a different meaning; no bounds there.
template <class Body, int MinBlocks>
__global__ void task_kernel_bounded(Body body, int64_t n)
#else
template <class Body, int MinBlocks>
__global__ void __launch_bounds__(threads_per_block, MinBlocks) task_kernel_bounded(Body body, int64_t n)
#endif
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        body(i);
}

// Body::min_blocks, if declared: minimum resident blocks per SM (0: none).
template <class Body, class = void>
struct min_blocks_of : std::integral_constant<int, 0> {};
template <class Body>
struct min_blocks_of<Body, std::void_t<decltype(Body::min_blocks)>>
    : std::integral_constant<int, Body::min_blocks> {};

struct GpuExec {
    hipStream_t stream;

    template <class Body>
    void launch(int64_t n, const Body& body) const
    {
        if (n <= 0)
            return;
        const int64_t blocks = (n + threads_per_block - 1) / threads_per_block;
        constexpr int min_blocks = min_blocks_of<Body>::value;
        void (*kernel)(Body, int64_t);
        if constexpr (min_blocks > 0)
            kernel = task_kernel_bounded<Body, min_blocks>;
        else
            kernel = task_kernel<Body>;
        hipLaunchKernelGGL(kernel, dim3(unsigned(blocks)), dim3(threads_per_block), 0, stream, body,
                           n);
        gpu::check(hipGetLastError(), "kernel launch");
    }

    void zero(void* p, size_t bytes) const
    {
        gpu::check(hipMemsetAsync(p, 0, bytes, stream), "memset");
    }
};

GpuExec exec_for(void* stream) { return GpuExec{static_cast<hipStream_t>(stream)}; }

} // namespace

void run_prepare(const PrepareArgs& a) { auto ex = exec_for(a.stream); dispatch_prepare(ex, a); }
void run_waveform(const WaveformArgs& a) { auto ex = exec_for(a.stream); dispatch_waveform(ex, a); }
void run_statistic(const StatisticArgs& a) { auto ex = exec_for(a.stream); dispatch_statistic(ex, a); }
void run_inner_product(const InnerProductArgs& a) { auto ex = exec_for(a.stream); dispatch_inner_product(ex, a); }
void run_semicoherent(const SemiCoherentArgs& a) { auto ex = exec_for(a.stream); dispatch_semicoherent(ex, a); }
void run_tracks(const TrackArgs& a) { auto ex = exec_for(a.stream); dispatch_tracks(ex, a); }
void synchronize(void* stream)
{
    gpu::check(hipStreamSynchronize(static_cast<hipStream_t>(stream)), "stream synchronize");
}

} // namespace backend
} // namespace gwtf
