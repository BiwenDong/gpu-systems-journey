// Week 1 Day 5: pageable vs pinned host memory, H2D / D2H bandwidth at N = 64M floats (256 MB)
//   A: pageable, h_c freshly malloc'd (never touched)  -> same as day 4
//   B: pageable, h_c memset before timing               -> pages already faulted in
//   C: pinned (cudaMallocHost)
// For each case: "first" = the very first copy in that direction, "best" = fastest of REPS more copies.

//nvcc -O3 -arch=sm_75 pinned.cu -o pinned && ./pinned
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do {                                              \
    cudaError_t e_ = (call);                                               \
    if (e_ != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error '%s' at %s:%d\n",                      \
                cudaGetErrorString(e_), __FILE__, __LINE__);               \
        exit(1);                                                           \
    }                                                                      \
} while (0)

static const size_t N     = 64ull << 20;          // 64M floats
static const size_t BYTES = N * sizeof(float);    // 256 MB
static const int    REPS  = 5;

static float ms_copy(void* dst, const void* src, cudaMemcpyKind kind,
                     cudaEvent_t start, cudaEvent_t stop) {
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(dst, src, BYTES, kind));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

static double gbps(float ms) { return BYTES / (ms * 1e6); }

static void run(const char* label, float* h_a, float* h_c, float* d) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));

    // H2D
    float h2d_first = ms_copy(d, h_a, cudaMemcpyHostToDevice, s, e);
    float h2d_best  = 1e30f;
    for (int r = 0; r < REPS; ++r) {
        float ms = ms_copy(d, h_a, cudaMemcpyHostToDevice, s, e);
        if (ms < h2d_best) h2d_best = ms;
    }

    // D2H
    float d2h_first = ms_copy(h_c, d, cudaMemcpyDeviceToHost, s, e);
    float d2h_best  = 1e30f;
    for (int r = 0; r < REPS; ++r) {
        float ms = ms_copy(h_c, d, cudaMemcpyDeviceToHost, s, e);
        if (ms < d2h_best) d2h_best = ms;
    }

    // round-trip check: h_c must equal h_a
    bool ok = (memcmp(h_a, h_c, BYTES) == 0);

    printf("%-20s | H2D first %6.2f  best %6.2f GB/s | D2H first %6.2f  best %6.2f GB/s | %s\n",
           label, gbps(h2d_first), gbps(h2d_best), gbps(d2h_first), gbps(d2h_best),
           ok ? "OK" : "MISMATCH");

    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
}

static void fill(float* p) {
    for (size_t i = 0; i < N; ++i) p[i] = (float)(i % 1000) * 0.5f;
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s | N = %zu floats (%zu MB)\n\n", prop.name, N, BYTES >> 20);

    CUDA_CHECK(cudaFree(0));  // create the context before any timing

    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, BYTES));

    // A: pageable, h_c never touched
    float* h_a = (float*)malloc(BYTES);
    float* h_c = (float*)malloc(BYTES);
    if (!h_a || !h_c) { fprintf(stderr, "malloc failed\n"); return 1; }
    fill(h_a);
    run("A pageable", h_a, h_c, d);
    free(h_c);

    // B: pageable, h_c touched (memset) before timing
    h_c = (float*)malloc(BYTES);
    if (!h_c) { fprintf(stderr, "malloc failed\n"); return 1; }
    memset(h_c, 1, BYTES);
    run("B pageable+memset", h_a, h_c, d);
    free(h_c);
    free(h_a);

    // C: pinned
    float *p_a = nullptr, *p_c = nullptr;
    CUDA_CHECK(cudaMallocHost(&p_a, BYTES));
    CUDA_CHECK(cudaMallocHost(&p_c, BYTES));
    fill(p_a);
    run("C pinned", p_a, p_c, d);
    CUDA_CHECK(cudaFreeHost(p_a));
    CUDA_CHECK(cudaFreeHost(p_c));

    CUDA_CHECK(cudaFree(d));
    return 0;
}



// C:\Users\Dong\Desktop\gpu-systems-journey\01-cuda-basics\w1-vector-add-transpose>pinned.exe
// Device: NVIDIA GeForce RTX 4070 | N = 67108864 floats (256 MB)

// A pageable           | H2D first  13.68  best  13.96 GB/s | D2H first   4.28  best  13.33 GB/s | OK
// B pageable+memset    | H2D first  12.77  best  12.31 GB/s | D2H first  12.05  best  12.41 GB/s | OK
// C pinned             | H2D first  21.29  best  21.45 GB/s | D2H first  15.74  best  15.78 GB/s | OK

// C:\Users\Dong\Desktop\gpu-systems-journey\01-cuda-basics\w1-vector-add-transpose>




// /content# nvcc -O3 -arch=sm_75 pinned.cu -o pinned && ./pinned                  
// Device: Tesla T4 | N = 67108864 floats (256 MB)

// A pageable           | H2D first   4.36  best   4.41 GB/s | D2H first   1.30  best   4.28 GB/s | OK
// B pageable+memset    | H2D first   4.12  best   4.29 GB/s | D2H first   1.20  best   4.03 GB/s | OK
// C pinned             | H2D first  12.34  best  12.37 GB/s | D2H first  13.15  best  13.15 GB/s | OK
// /content# ^C