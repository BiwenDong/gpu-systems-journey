#define TILE 32
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#include <atomic>
#include <cstring>
#include <fstream>
typedef void (*TransposeKernel)(const float*, float*, int, int);
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error: %s (code %d)\n  at %s:%d\n  call: %s\n", \
                    cudaGetErrorString(err_), (int)err_,                   \
                    __FILE__, __LINE__, #call);                            \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(
        steady_clock::now().time_since_epoch()
    ).count();
}

template<int PAD, int BLOCK_ROWS=8>
__global__ void transpose_tiled(const float* in, float* out, int rows, int cols)
{
    __shared__ float tile[TILE][TILE+PAD];

    #pragma unroll
    for(int i=0;i<TILE;i+=BLOCK_ROWS){
        int x = blockIdx.x*TILE+threadIdx.x;
        int y = blockIdx.y*TILE+threadIdx.y+i;
        if (x<cols&&y<rows)
            tile[threadIdx.y+i][threadIdx.x] = in[y*cols+x];
    }

    __syncthreads();

    #pragma unroll
    for(int i=0;i<TILE;i+=BLOCK_ROWS){
        int x = blockIdx.y*TILE+threadIdx.x;
        int y = blockIdx.x*TILE+threadIdx.y+i;
        if (x<rows&&y<cols)
            out[y*rows+x] = tile[threadIdx.x][threadIdx.y+i];
    }
    
}

__global__ void transpose_naive(const float* in, float* out, int rows, int cols)
{
    int x = blockIdx.x*blockDim.x+threadIdx.x;
    int y = blockIdx.y*blockDim.y+threadIdx.y;
    if (x<cols&&y<rows)
        out[x*rows+y] = in[y*cols+x];
}


static void matTransCPU(const float* a, float* b, int row, int col) {
  for (int i = 0; i < row; ++i)
    for (int j = 0; j < col; ++j)
      b[j * row + i] = a[i * col + j];
}

float time_kernel(TransposeKernel k, dim3 grid, dim3 block,
                  const float* d_in, float* d_out, int rows, int cols, int repeat){
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    cudaEvent_t w0,w1;
    CUDA_CHECK(cudaEventCreate(&w0));
    CUDA_CHECK(cudaEventCreate(&w1));
    // time_kernel 里替换那一次热身
    cudaEventRecord(w0);
    float warmMs = 0;
    while (warmMs < 200.0f) {           // 至少跑满 200 ms
        k<<<grid, block>>>(d_in, d_out, rows, cols);
        cudaEventRecord(w1); cudaEventSynchronize(w1);
        cudaEventElapsedTime(&warmMs, w0, w1);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int r = 0; r < repeat; ++r) k<<<grid, block>>>(d_in, d_out, rows, cols);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaGetLastError());
    float kTotMs;
    CUDA_CHECK(cudaEventElapsedTime(&kTotMs, e0, e1));
    float kAvgMs = kTotMs / repeat;
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));

    CUDA_CHECK(cudaEventDestroy(w0));
    CUDA_CHECK(cudaEventDestroy(w1));
    return kAvgMs;
}

int count_mismatch(const float* a, const float* b, int size) {
    int count = 0;
    for (int i = 0; i < size; ++i) {
        if (a[i] != b[i]) {                                   // 第 95 行
            if (count < 10) {
                printf("Mismatch at index %d: a=%f, b=%f\n", i, a[i], b[i]);
            }
            count++;
        }
    }
    return count;
}

float D2D_copy_time(const float* d_in, float* d_out, size_t bytes, int repeat) {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 5; ++i)   // 热身；放在 kernel 计时之后调用的话 GPU 已经升频
        CUDA_CHECK(cudaMemcpyAsync(d_out, d_in, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int r = 0; r < repeat; ++r)
        CUDA_CHECK(cudaMemcpyAsync(d_out, d_in, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    return ms / repeat;
}
int main(){
    std::ofstream csv("transpose_results.csv");

    if (!csv.is_open()) {
        printf("Failed to open CSV file!\n");
        return 1;
    }

    // CSV Header
    csv << "Rows,Cols,"
        << "Tile_ms,Tile_Padding_ms,Naive_ms,"
        << "Tile_GBps,Tile_Padding_GBps,Naive_GBps,"
        << "Mismatch_Tile,Mismatch_Padding,Mismatch_Naive,"
        << "D2D_Copy_GBps,CPU_ms\n";
    int sizes[][2] = {{1000, 777}, {1024, 1024}, {2048, 2048}, {4096, 4096}, {8192, 8192}};

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s, SMs: %d\n", prop.name, prop.multiProcessorCount);
 
    for (int s = 0; s < 5; s++) {
        int rows = sizes[s][0];
        int cols = sizes[s][1];

        size_t bytes = (size_t)rows * cols * sizeof(float);

        float *d_a, *d_b;
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));

        float *h_a = (float*)malloc(bytes);
        float *h_b = (float*)malloc(bytes);
        float *h_Ref = (float*)malloc(bytes);
        for(int i=0;i<rows*cols;i++){
          h_a[i]=rand() / (float)RAND_MAX;
        }
        CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));

        dim3 block(32, 8);
        dim3 gridTile ((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
        dim3 gridNaive((cols + 32 - 1) / 32,     (rows + 8 - 1) / 8);

        matTransCPU(h_a, h_Ref, rows, cols);
        double c0 = nowMs();
        for (int r = 0; r < 20; ++r) {
            matTransCPU(h_a, h_Ref, rows, cols);
            std::atomic_signal_fence(std::memory_order_seq_cst);  // 编译器屏障
        }
        double cpuMs = (nowMs() - c0) / 20;
        CUDA_CHECK(cudaMemset(d_b, 0xFF, bytes));
        float t0 = time_kernel(transpose_tiled<0, 8>, gridTile, block, d_a, d_b, rows, cols, 20);
        CUDA_CHECK(cudaMemcpy(h_b, d_b, bytes, cudaMemcpyDeviceToHost));
        int errors_t0 = count_mismatch(h_b, h_Ref, rows * cols);
        CUDA_CHECK(cudaMemset(d_b, 0xFF, bytes));
        float t1 = time_kernel(transpose_tiled<1, 8>, gridTile, block, d_a, d_b, rows, cols, 20);
        CUDA_CHECK(cudaMemcpy(h_b, d_b, bytes, cudaMemcpyDeviceToHost));
        int errors_t1 = count_mismatch(h_b, h_Ref, rows * cols);
        CUDA_CHECK(cudaMemset(d_b, 0xFF, bytes));
        float t2 = time_kernel(transpose_naive, gridNaive, block, d_a, d_b, rows, cols, 20);
        CUDA_CHECK(cudaMemcpy(h_b, d_b, bytes, cudaMemcpyDeviceToHost));
        int errors_t2 = count_mismatch(h_b, h_Ref, rows * cols);

        float Gbps0 = 2.0 * bytes / (t0 * 1e-3) / 1e9;
        float Gbps1 = 2.0 * bytes / (t1 * 1e-3) / 1e9;
        float Gbps2 = 2.0 * bytes / (t2 * 1e-3) / 1e9;

        float d2d_time = D2D_copy_time(d_a, d_b, bytes, 20);
        printf(
            "Rows: %d, Cols: %d\n"
            "Tile: %.4f ms, Tile+Padding: %.4f ms, Naive: %.4f ms\n"
            "Bandwidth: %.2f, %.2f, %.2f GB/s\n"
            "Mismatches: %d, %d, %d\n",
            rows, cols,
            t0, t1, t2,
            Gbps0, Gbps1, Gbps2,
            errors_t0, errors_t1, errors_t2
        );

        printf("D2D copy time: %f ms\n", d2d_time);
        printf("D2D copy bandwidth: %.2f GB/s\n", 2.0 * bytes / (d2d_time * 1e-3) / 1e9);
        printf("CPU time: %f ms\n\n", cpuMs);

        // Write CSV
        csv << rows << "," << cols << ","
            << t0 << "," << t1 << "," << t2 << ","
            << Gbps0 << "," << Gbps1 << "," << Gbps2 << ","
            << errors_t0 << "," << errors_t1 << "," << errors_t2 << ","
            << 2.0 * bytes / (d2d_time * 1e-3) / 1e9 << ","  << cpuMs << "\n";

        CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
        free(h_a); free(h_b); free(h_Ref);

    }
    csv.close();

    return 0;
}