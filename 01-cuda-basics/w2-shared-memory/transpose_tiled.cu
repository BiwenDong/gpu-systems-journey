#define TILE 32
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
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

template<int PAD>
__global__ void transpose_tiled(const float* in, float* out, int rows, int cols)
{
    __shared__ float tile[TILE][TILE+PAD];

    int x = blockIdx.x*TILE+threadIdx.x;
    int y = blockIdx.y*TILE+threadIdx.y;
    if (x<cols&&y<rows)
        tile[threadIdx.y][threadIdx.x] = in[y*cols+x];

    __syncthreads();

    x = blockIdx.y*TILE+threadIdx.x;
    y = blockIdx.x*TILE+threadIdx.y;
    if (x<rows&& y<cols)
        out[y*rows+x] = tile[threadIdx.x][threadIdx.y];
}

float time_kernel(TransposeKernel k, dim3 grid, dim3 block,
                  const float* d_in, float* d_out, int rows, int cols, int repeat){
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0));
      CUDA_CHECK(cudaEventCreate(&e1));

      k<<<grid, block>>>(d_in, d_out, rows, cols);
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
      return kAvgMs;
}
int main(){

    int row = 1000;
    int col = 777;
    int sizes[][2] = {{1000, 777}, {1024, 1024}, {2048, 2048}, {4096, 4096}, {8192, 8192}};

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s, SMs: %d\n", prop.name, prop.multiProcessorCount);

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));
 
    for (int s = 0; s < 5; s++) {
        int rows = sizes[s][0];
        int cols = sizes[s][1];

        size_t bytes = (size_t)rows * cols * sizeof(float);

        float *d_a, *d_b;
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));

        float *h_a = (float*)malloc(bytes);
        float *h_b = (float*)malloc(bytes);
        for(int i=0;i<rows*cols;i++){
          h_a[i]=i;
        }
        CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));

        dim3 block(TILE, TILE);
        dim3 grid((cols+TILE-1)/TILE, (rows+TILE-1)/TILE);

        float t0 = time_kernel(transpose_tiled<0>, grid, block, d_a, d_b, rows, cols, 20);
        float t1 = time_kernel(transpose_tiled<1>, grid, block, d_a, d_b, rows, cols, 20);
        float Gbps0 = 2.0 * bytes / (t0 * 1e-3) / 1e9;
        float Gbps1 = 2.0 * bytes / (t1 * 1e-3) / 1e9;
        printf("Rows: %d, Cols: %d, t0: %f ms, t1: %f ms, Gbps0: %f, Gbps1: %f\n", rows, cols, t0, t1, Gbps0, Gbps1);

        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        free(h_a); free(h_b);
    }
    // CUDA_CHECK(cudaFree(d_a));
    // CUDA_CHECK(cudaFree(d_b));
    // free(h_a); free(h_b); free(check);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
    cudaEventDestroy(e3);
    return 0;


}