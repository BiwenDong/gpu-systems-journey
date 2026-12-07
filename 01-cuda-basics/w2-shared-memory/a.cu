#define TILE 32
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#include <atomic>
#include <cstring>
#include <fstream>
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
template<int PAD, int BLOCK_ROWS=8>
__global__ void transpose_tiled(const float* in, float* out, int rows, int cols){
    __shared__ float tile[TILE][TILE+PAD];

    for(int i=0; i<TILE; i+=BLOCK_ROWS){
        int x = blockIdx.x*TILE+threadIdx.x;
        int y = blockIdx.y*TILE+threadIdx.y+i;
        if(x<cols && y<rows){
            tile[threadIdx.y+i][threadIdx.x] = in[y*cols+x];
        }
    }

    __syncthreads();


    for(int i=0; i<TILE; i+=BLOCK_ROWS){
        int x = blockIdx.y*TILE+threadIdx.x;
        int y = blockIdx.x*TILE+threadIdx.y+i;
        if(x<rows&&y<cols){
            out[y*rows+x]=tile[threadIdx.x][threadIdx.y+i];
        }
    }
}


int main(){
    int cols = 1000;
    int rows = 777;
    size_t bytes = cols * rows * sizeof(float);
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_check= (float*)malloc(bytes);

    float *d_a;
    float *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));

    for (int i = 0; i < rows*cols; ++i) h_a[i] = (float)rand() / RAND_MAX;

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));

    dim3 block(32, 8);
    dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_tiled<1, 8><<<grid, block>>>(d_a, d_b, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_b, d_b, bytes, cudaMemcpyDeviceToHost));


    for(int i=0;i<rows;i++){
        for(int j=0;j<cols;j++){
            h_check[j*rows+i]=h_a[i*cols+j];
        }
    }

    int count = 0;
    for (int i = 0; i < cols*rows; ++i) {
        if (h_check[i] != h_b[i]) {                                   // 第 95 行
            if (count < 10) {
                printf("Mismatch at index %d: a=%f, b=%f\n", i, h_check[i], h_b[i]);
            }
            count++;
        }
    }
    printf("mismatches: %d\n", count);

    free(h_a);
    free(h_b);
    free(h_check);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
}