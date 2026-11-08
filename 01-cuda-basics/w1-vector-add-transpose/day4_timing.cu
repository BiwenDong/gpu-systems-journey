%%writefile day4_timing.cu
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err__ = (call);                                            \
    if (err__ != cudaSuccess) {                                            \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
              cudaGetErrorString(err__));                                  \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)

__global__ void vecAddKernel(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

static void vecAddCPU(const float* a, const float* b, float* c, int n) {
  for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

// CPU 侧计时（只用于 CPU 代码和一次性的初始化开销）
static double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main() {
  const int REPEAT = 20;
  const int BLOCK = 256;

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("Device: %s, SMs: %d\n", prop.name, prop.multiProcessorCount);

  // 0. 第一次调用 CUDA API 会创建 context，这个代价只付一次
  double t0 = nowMs();
  CUDA_CHECK(cudaFree(0));
  printf("CUDA context init (first API call): %.2f ms\n\n", nowMs() - t0);

  cudaEvent_t e0, e1, e2, e3;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventCreate(&e2));
  CUDA_CHECK(cudaEventCreate(&e3));

  printf("%10s | %9s | %8s %9s %9s %8s %9s | %8s %8s | %7s\n",
         "N", "CPU ms", "H2D ms", "k 1st ms", "k avg ms", "D2H ms", "GPU tot",
         "spd(k)", "spd(tot)", "k GB/s");
  printf("-----------------------------------------------------------------"
         "--------------------------------------\n");

  for (int n = 1 << 10; n <= 1 << 26; n <<= 2) {
    size_t bytes = (size_t)n * sizeof(float);
    float* ha = (float*)malloc(bytes);
    float* hb = (float*)malloc(bytes);
    float* hc = (float*)malloc(bytes);
    float* hcRef = (float*)malloc(bytes);
    if (!ha || !hb || !hc || !hcRef) { fprintf(stderr, "host malloc failed\n"); return 1; }
    for (int i = 0; i < n; ++i) {
      ha[i] = (float)(i % 1000) * 0.001f;
      hb[i] = (float)((i * 7) % 1000) * 0.002f;
    }

    // ---- CPU：先跑一次热身（让页面真正分配、进缓存），再取平均 ----
    vecAddCPU(ha, hb, hcRef, n);
    double c0 = nowMs();
    for (int r = 0; r < REPEAT; ++r) {
      vecAddCPU(ha, hb, hcRef, n);
      asm volatile("" ::: "memory");  // 编译器屏障，防止 -O3 把重复调用合并掉
    }
    double cpuMs = (nowMs() - c0) / REPEAT;

    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc(&da, bytes));
    CUDA_CHECK(cudaMalloc(&db, bytes));
    CUDA_CHECK(cudaMalloc(&dc, bytes));
    int grid = (n + BLOCK - 1) / BLOCK;

    // ---- GPU 端到端：H2D -> kernel(第一次) -> D2H，各段分别计时 ----
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(da, ha, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    vecAddKernel<<<grid, BLOCK>>>(da, db, dc, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaMemcpy(hc, dc, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    float h2dMs, kFirstMs, d2hMs;
    CUDA_CHECK(cudaEventElapsedTime(&h2dMs, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&kFirstMs, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(&d2hMs, e2, e3));

    // ---- 只测 kernel：热身一次，再连续跑 REPEAT 次取平均 ----
    vecAddKernel<<<grid, BLOCK>>>(da, db, dc, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int r = 0; r < REPEAT; ++r) vecAddKernel<<<grid, BLOCK>>>(da, db, dc, n);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaGetLastError());
    float kTotMs;
    CUDA_CHECK(cudaEventElapsedTime(&kTotMs, e0, e1));
    float kAvgMs = kTotMs / REPEAT;

    // ---- 正确性 ----
    int mismatches = 0;
    for (int i = 0; i < n; ++i)
      if (fabsf(hc[i] - hcRef[i]) > 1e-5f) ++mismatches;

    double gpuTotMs = h2dMs + kAvgMs + d2hMs;
    double gbps = 3.0 * bytes / (kAvgMs * 1e-3) / 1e9;  // 读 a、读 b、写 c

    printf("%10d | %9.4f | %8.4f %9.4f %9.4f %8.4f %9.4f | %8.2f %8.2f | %7.1f%s\n",
           n, cpuMs, h2dMs, kFirstMs, kAvgMs, d2hMs, gpuTotMs,
           cpuMs / kAvgMs, cpuMs / gpuTotMs, gbps,
           mismatches ? "  <-- MISMATCH!" : "");

    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dc));
    free(ha); free(hb); free(hc); free(hcRef);
  }

  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaEventDestroy(e2));
  CUDA_CHECK(cudaEventDestroy(e3));
  return 0;
}


// /content# nvcc -O3 -arch=sm_75 day4_timing.cu -o day4 && ./day4
// Device: Tesla T4, SMs: 40
// CUDA context init (first API call): 169.43 ms

//          N |    CPU ms |   H2D ms  k 1st ms  k avg ms   D2H ms   GPU tot |   spd(k) spd(tot) |  k GB/s
// -------------------------------------------------------------------------------------------------------
//       1024 |    0.0002 |   0.0406    0.1397    0.0040   0.0242    0.0688 |     0.06     0.00 |     3.1
//       4096 |    0.0010 |   0.0442    0.0152    0.0041   0.0337    0.0820 |     0.25     0.01 |    12.0
//      16384 |    0.0053 |   0.0956    0.0109    0.0044   0.1094    0.2094 |     1.20     0.03 |    44.7
//      65536 |    0.0236 |   0.2171    0.0159    0.0042   0.3074    0.5287 |     5.67     0.04 |   188.5
//     262144 |    0.1311 |   0.6838    0.0174    0.0069   0.9117    1.6023 |    19.11     0.08 |   458.5
//    1048576 |    0.5355 |   2.1500    0.0518    0.0506   3.5982    5.7987 |    10.59     0.09 |   248.7
//    4194304 |    3.0466 |   7.4572    0.1934    0.1935  11.1023   18.7530 |    15.74     0.16 |   260.1
//   16777216 |   15.7333 |  28.7482    0.7779    0.7666  47.3454   76.8602 |    20.52     0.20 |   262.6
//   67108864 |   71.9086 | 118.2529    3.0653    3.0590 224.8952  346.2070 |    23.51     0.21 |   263.3
// /content# 

