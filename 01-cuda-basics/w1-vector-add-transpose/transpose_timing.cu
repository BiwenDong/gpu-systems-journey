// transpose_timing.cu — Week 1 Day 4 选做：朴素转置的计时，与 CPU 和 D2D 拷贝对比
// Colab (T4):
//   !nvcc -O3 -arch=sm_75 transpose_timing.cu -o trans && ./trans
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>
#include <atomic>
#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err__ = (call);                                            \
    if (err__ != cudaSuccess) {                                            \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
              cudaGetErrorString(err__));                                  \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)

// a 是 row x col（行主序），b 是 col x row
__global__ void matTransKernel(const float* a, float* b, int row, int col) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;  // 列号
  int y = blockIdx.y * blockDim.y + threadIdx.y;  // 行号
  if (x < col && y < row) b[x * row + y] = a[y * col + x];
}

static void matTransCPU(const float* a, float* b, int row, int col) {
  for (int i = 0; i < row; ++i)
    for (int j = 0; j < col; ++j)
      b[j * row + i] = a[i * col + j];
}

static double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main() {
  const int REPEAT = 20;
  const int sizes[] = {256, 512, 1024, 2048, 4096, 8192};

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("Device: %s, SMs: %d\n", prop.name, prop.multiProcessorCount);

  double t0 = nowMs();
  CUDA_CHECK(cudaFree(0));
  printf("CUDA context init (first API call): %.2f ms\n\n", nowMs() - t0);

  cudaEvent_t e0, e1, e2, e3;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventCreate(&e2));
  CUDA_CHECK(cudaEventCreate(&e3));

  printf("%11s | %9s | %8s %9s %8s %9s | %8s %8s | %7s %8s\n",
         "row x col", "CPU ms", "H2D ms", "k avg ms", "D2H ms", "GPU tot",
         "spd(k)", "spd(tot)", "k GB/s", "D2D GB/s");
  printf("-----------------------------------------------------------------"
         "------------------------------------\n");

  for (int s : sizes) {
    int row = s, col = s;
    size_t n = (size_t)row * col;
    size_t bytes = n * sizeof(float);

    float* ha = (float*)malloc(bytes);    // 输入
    float* hb = (float*)malloc(bytes);    // GPU 结果
    float* hRef = (float*)malloc(bytes);  // CPU 结果
    if (!ha || !hb || !hRef) { fprintf(stderr, "host malloc failed\n"); return 1; }
    for (size_t i = 0; i < n; ++i) ha[i] = (float)(i % 1000003);

    // ---- CPU：热身一次，再取平均 ----
    matTransCPU(ha, hRef, row, col);
    double c0 = nowMs();
    for (int r = 0; r < REPEAT; ++r) {
      matTransCPU(ha, hRef, row, col);
      std::atomic_signal_fence(std::memory_order_seq_cst);  // 编译器屏障
    }
    double cpuMs = (nowMs() - c0) / REPEAT;

    float *da, *db;
    CUDA_CHECK(cudaMalloc(&da, bytes));
    CUDA_CHECK(cudaMalloc(&db, bytes));
    dim3 block(16, 16);
    dim3 grid((col + block.x - 1) / block.x, (row + block.y - 1) / block.y);

    // 初始化 GPU 结果缓冲区，提前创建页表，防止Page Fault 影响计时
    memset(hb, 0, bytes);

    // ---- GPU 端到端：H2D -> kernel -> D2H ----
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(da, ha, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    matTransKernel<<<grid, block>>>(da, db, row, col);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaMemcpy(hb, db, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));
    float h2dMs, d2hMs;
    CUDA_CHECK(cudaEventElapsedTime(&h2dMs, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&d2hMs, e2, e3));

    // ---- 只测 kernel：热身一次，再取平均 ----
    matTransKernel<<<grid, block>>>(da, db, row, col);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int r = 0; r < REPEAT; ++r) matTransKernel<<<grid, block>>>(da, db, row, col);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaGetLastError());
    float kTotMs;
    CUDA_CHECK(cudaEventElapsedTime(&kTotMs, e0, e1));
    float kAvgMs = kTotMs / REPEAT;

    // ---- 参照：显存到显存的直接拷贝（同样读一遍、写一遍，但完全连续）----
    CUDA_CHECK(cudaMemcpy(db, da, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int r = 0; r < REPEAT; ++r)
      CUDA_CHECK(cudaMemcpy(db, da, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float d2dTotMs;
    CUDA_CHECK(cudaEventElapsedTime(&d2dTotMs, e0, e1));
    float d2dAvgMs = d2dTotMs / REPEAT;

    // ---- 正确性（转置是纯拷贝，结果应完全相等）----
    size_t mismatches = 0;
    for (size_t i = 0; i < n; ++i)
      if (hb[i] != hRef[i]) ++mismatches;

    double gpuTotMs = h2dMs + kAvgMs + d2hMs;
    double kGbps = 2.0 * bytes / (kAvgMs * 1e-3) / 1e9;      // 读 a、写 b
    double d2dGbps = 2.0 * bytes / (d2dAvgMs * 1e-3) / 1e9;  // 读一遍、写一遍

    printf("%5d x %-5d | %9.4f | %8.4f %9.4f %8.4f %9.4f | %8.2f %8.2f | %7.1f %8.1f%s\n",
           row, col, cpuMs, h2dMs, kAvgMs, d2hMs, gpuTotMs,
           cpuMs / kAvgMs, cpuMs / gpuTotMs, kGbps, d2dGbps,
           mismatches ? "  <-- MISMATCH!" : "");

    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    free(ha); free(hb); free(hRef);
  }

  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaEventDestroy(e2));
  CUDA_CHECK(cudaEventDestroy(e3));
  return 0;
}

 // Device: NVIDIA GeForce RTX 4070, SMs: 46
// CUDA context init (first API call): 84.94 ms

//   row x col |    CPU ms |   H2D ms  k avg ms   D2H ms   GPU tot |   spd(k) spd(tot) |  k GB/s D2D GB/s
// -----------------------------------------------------------------------------------------------------
//   256 x 256   |    0.1360 |   0.0545    0.0057   0.0671    0.1273 |    23.93     1.07 |    92.3     76.6
//   512 x 512   |    0.6519 |   0.1025    0.0104   0.1839    0.2968 |    62.90     2.20 |   202.4     80.5
//  1024 x 1024  |    3.7875 |   0.4602    0.0267   0.4401    0.9270 |   141.99     4.09 |   314.5    905.2
//  2048 x 2048  |   20.2467 |   1.4891    0.1014   1.4857    3.0762 |   199.72     6.58 |   331.0   1743.0
//  4096 x 4096  |  148.5982 |   5.9375    0.4500   5.1484   11.5360 |   330.18    12.88 |   298.2    400.3
//  8192 x 8192  |  781.8406 |  82.3336    1.7550  86.1332  170.2218 |   445.50     4.59 |   305.9    440.4
// PS C:\Users\Dong\Desktop\gpu-systems-journey\01-cuda-basics\w1-vector-add-transpose> 