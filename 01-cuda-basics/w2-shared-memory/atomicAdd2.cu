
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

__global__ void FMA1(float* d_out, float* d_in, float* d_in2, int N);

__global__ void atomicAddKernel(float* d_out, float* d_in, float* d_in2, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        atomicAdd(d_out, d_in[i]*d_in2[i]);
    }
}


__global__ void treeReduce(float* d_out, float* d_in, float* d_in2, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < size) ? d_in[i] * d_in2[i] : 0.0f;

     __syncthreads();

    for(int s=1;s<blockDim.x;s*=2){
        if(tid%(2*s)==0){
            sdata[tid]+=sdata[tid+s];
        }
         __syncthreads();
    }
    // Write result for this block to global memory
    if (tid == 0) {
        atomicAdd(d_out, sdata[0]);
    }

}

__global__ void treeReduceSeq(float* d_out, float* d_in, float* d_in2, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < size) ? d_in[i] * d_in2[i] : 0.0f;

     __syncthreads();

    for(int s=blockDim.x/2; s>0; s>>=1){
        if(tid<s){
            sdata[tid]+=sdata[tid+s];
        }
         __syncthreads();
    }
    // Write result for this block to global memory
    if (tid == 0) {
        atomicAdd(d_out, sdata[0]);
    }

}

__global__ void treeReduceSeqDouble(float* d_out, float* d_in, float* d_in2, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    float sum = 0.0f;
    if(i+blockDim.x<size){
        sum = d_in[i]*d_in2[i]+d_in[blockDim.x+i]*d_in2[blockDim.x+i];
    }else if(i<size){
        sum = d_in[i]*d_in2[i];
    }       
    sdata[tid] = sum;
    __syncthreads();

    for(int s=blockDim.x/2; s>0; s>>=1){
        if(tid<s){
            sdata[tid]+=sdata[tid+s];
        }
         __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_out, sdata[0]);
    }
        
}

__global__ void reduceV5a(float* d_out, float* d_in, float* d_in2, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    float sum = 0.0f;
    if(i+blockDim.x<size){
        sum = d_in[i]*d_in2[i]+d_in[blockDim.x+i]*d_in2[blockDim.x+i];
    }else if(i<size){
        sum = d_in[i]*d_in2[i];
    }       
    sdata[tid] = sum;
    __syncthreads();

    for(int s=blockDim.x/2; s>16; s>>=1){
        if(tid<s){
            sdata[tid]+=sdata[tid+s];
        }
         __syncthreads();
    }
    if(tid<32){
        float val = sdata[tid];
        for(int s=16; s>0; s>>=1){
            float temp = __shfl_down_sync(0xffffffff, val, s);
            val += temp;
        }
        if (tid == 0) {
            atomicAdd(d_out, val);
        }
    }


        
}

// v5b: 8 warps/block，每个 warp 独立做 5 次 shuffle（32→1），
// 结果写 sdata[warp_id]，__syncthreads，
// 最后由 warp0 读 8 个结果再做 3 次 shuffle（8→4→2→1）。
__global__ void reduceV5b(float* d_out, float* d_in, float* d_in2, int size) {
    extern __shared__ float sdata[];   // 只需 8 个 float
    int tid     = threadIdx.x;
    int warp_id = tid / 32;
    int lane    = tid % 32;
    int i       = blockIdx.x * blockDim.x * 2 + tid;

    // 双倍加载
    float sum = 0.0f;
    if (i + blockDim.x < size) {
        sum = d_in[i] * d_in2[i] + d_in[i + blockDim.x] * d_in2[i + blockDim.x];
    } else if (i < size) {
        sum = d_in[i] * d_in2[i];
    }

    // 阶段 1：8 个 warp 同时各做 5 次 shuffle（32→16→8→4→2→1）
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, s);
    }

    // 每个 warp 的 lane 0 把结果写进 sdata
    if (lane == 0) {
        sdata[warp_id] = sum;
    }
    __syncthreads();

    // 阶段 2：warp 0 读 8 个 warp 的结果，再做 3 次 shuffle（8→4→2→1）
    if (warp_id == 0) {
        float val = (lane < 8) ? sdata[lane] : 0.0f;
        for (int s = 4; s > 0; s >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, s);
        }
        if (lane == 0) {
            atomicAdd(d_out, val);
        }
    }
}

float median3(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    if (a > b) { float t = a; a = b; b = t; }
    return b;
}

void warmup(void (*k)(float*, float*, float*, int),
            int grid, int block, size_t smem,
            float* d_out, float* d_in, float* d_in2, int N) {
    cudaEvent_t w0, w1;
    CUDA_CHECK(cudaEventCreate(&w0));
    CUDA_CHECK(cudaEventCreate(&w1));
    // 1. warmup：先 launch 几次，然后 cudaDeviceSynchronize()
    float warmMs = 0;
    cudaEventRecord(w0);
    while (warmMs < 200.0f) {
        k<<<grid, block, smem>>>(d_out, d_in, d_in2, N);

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(w1));
        CUDA_CHECK(cudaEventSynchronize(w1));
        CUDA_CHECK(cudaEventElapsedTime(&warmMs, w0, w1));
    }
    CUDA_CHECK(cudaEventDestroy(w0));
    CUDA_CHECK(cudaEventDestroy(w1));
}

float time_kernel(void (*k)(float*, float*, float*, int),
                  int grid, int block, size_t smem,
                  float* d_out, float* d_in, float* d_in2,
                  float* result, int N, int REPEAT) {
    warmup(k, grid, block, smem, d_out, d_in, d_in2, N);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float totalms = 0;
    for (int i = 0; i < REPEAT; i++) {
        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

        CUDA_CHECK(cudaEventRecord(start));
        k<<<grid, block, smem>>>(d_out, d_in, d_in2, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        totalms += milliseconds;
    }

    CUDA_CHECK(cudaMemcpy(result, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    float time = totalms / REPEAT;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return time;
}

void run(int N) {
    size_t bytes = N * sizeof(float);

    float *h_in = (float*)malloc(bytes);
    float *h_in2 = (float*)malloc(bytes);
    float *h_check = (float*)malloc(sizeof(float));
    float *h_out_ato = (float*)malloc(sizeof(float));
    float *h_out_tre = (float*)malloc(sizeof(float));
    float *h_out_tre_seq = (float*)malloc(sizeof(float));
    float *h_out_dbl     = (float*)malloc(sizeof(float));
    float *h_out_v5a     = (float*)malloc(sizeof(float));
    float *h_out_v5b     = (float*)malloc(sizeof(float));
    for (int i = 0; i < N; i++) {
        h_in[i] = rand()/(float)RAND_MAX;
        h_in2[i] = rand()/(float)RAND_MAX;
    }

    float *d_in, *d_out, *d_in2;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_in2, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in2, h_in2, bytes, cudaMemcpyHostToDevice));

    int grid = (N + 255) / 256, block = 256;
    int grid2 = (N + 511) / 512;  // 每 block 处理 2*blockDim.x 元素
    float time_ato     = median3(time_kernel(atomicAddKernel,     grid,  block, 0,                   d_out, d_in, d_in2, h_out_ato,     N, 20),
                                 time_kernel(atomicAddKernel,     grid,  block, 0,                   d_out, d_in, d_in2, h_out_ato,     N, 20),
                                 time_kernel(atomicAddKernel,     grid,  block, 0,                   d_out, d_in, d_in2, h_out_ato,     N, 20));
    float time_tre     = median3(time_kernel(treeReduce,          grid,  block, block*sizeof(float), d_out, d_in, d_in2, h_out_tre,     N, 20),
                                 time_kernel(treeReduce,          grid,  block, block*sizeof(float), d_out, d_in, d_in2, h_out_tre,     N, 20),
                                 time_kernel(treeReduce,          grid,  block, block*sizeof(float), d_out, d_in, d_in2, h_out_tre,     N, 20));
    float time_tre_seq = median3(time_kernel(treeReduceSeq,       grid,  block, block*sizeof(float), d_out, d_in, d_in2, h_out_tre_seq, N, 20),
                                 time_kernel(treeReduceSeq,       grid,  block, block*sizeof(float), d_out, d_in, d_in2, h_out_tre_seq, N, 20),
                                 time_kernel(treeReduceSeq,       grid,  block, block*sizeof(float), d_out, d_in, d_in2, h_out_tre_seq, N, 20));
    float time_dbl     = median3(time_kernel(treeReduceSeqDouble, grid2, block, block*sizeof(float), d_out, d_in, d_in2, h_out_dbl,     N, 20),
                                 time_kernel(treeReduceSeqDouble, grid2, block, block*sizeof(float), d_out, d_in, d_in2, h_out_dbl,     N, 20),
                                 time_kernel(treeReduceSeqDouble, grid2, block, block*sizeof(float), d_out, d_in, d_in2, h_out_dbl,     N, 20));
    float time_v5a     = median3(time_kernel(reduceV5a,           grid2, block, block*sizeof(float), d_out, d_in, d_in2, h_out_v5a,     N, 20),
                                 time_kernel(reduceV5a,           grid2, block, block*sizeof(float), d_out, d_in, d_in2, h_out_v5a,     N, 20),
                                 time_kernel(reduceV5a,           grid2, block, block*sizeof(float), d_out, d_in, d_in2, h_out_v5a,     N, 20));
    // v5b: sdata 只需 8 个 float（8 个 warp 各写一个结果）
    float time_v5b     = median3(time_kernel(reduceV5b,           grid2, block, 8*sizeof(float),     d_out, d_in, d_in2, h_out_v5b,     N, 20),
                                 time_kernel(reduceV5b,           grid2, block, 8*sizeof(float),     d_out, d_in, d_in2, h_out_v5b,     N, 20),
                                 time_kernel(reduceV5b,           grid2, block, 8*sizeof(float),     d_out, d_in, d_in2, h_out_v5b,     N, 20));

    memset(h_check, 0, sizeof(float));
    double check = 0;
    for(int i=0; i<N; i++){
        *h_check += h_in[i]*h_in2[i];
        check += h_in[i]*h_in2[i];
    }

    printf("=== N = %d (1<<%d) ===\n", N, __builtin_ctz(N));

    double rel_tre = fabs(*h_out_tre - check) / check;
    printf("tree:         gpu=%.9g ref=%.9g relerr=%.3e %s\n", *h_out_tre, check, rel_tre, rel_tre < 1e-4 ? "PASS" : "FAIL");

    double rel_ato = fabs(*h_out_ato - check) / check;
    printf("ato:          gpu=%.9g ref=%.9g relerr=%.3e %s\n", *h_out_ato, check, rel_ato, rel_ato < 1e-4 ? "PASS" : "FAIL");

    double rel_tre_seq = fabs(*h_out_tre_seq - check) / check;
    printf("tree_seq:     gpu=%.9g ref=%.9g relerr=%.3e %s\n", *h_out_tre_seq, check, rel_tre_seq, rel_tre_seq < 1e-4 ? "PASS" : "FAIL");

    double rel_dbl = fabs(*h_out_dbl - check) / check;
    printf("tree_seq_dbl: gpu=%.9g ref=%.9g relerr=%.3e %s\n", *h_out_dbl, check, rel_dbl, rel_dbl < 1e-4 ? "PASS" : "FAIL");

    double rel_v5a = fabs(*h_out_v5a - check) / check;
    printf("v5a:          gpu=%.9g ref=%.9g relerr=%.3e %s\n", *h_out_v5a, check, rel_v5a, rel_v5a < 1e-4 ? "PASS" : "FAIL");

    double rel_v5b = fabs(*h_out_v5b - check) / check;
    printf("v5b:          gpu=%.9g ref=%.9g relerr=%.3e %s\n", *h_out_v5b, check, rel_v5b, rel_v5b < 1e-4 ? "PASS" : "FAIL");

    float gbps_ato = 2.0 * bytes / (time_ato * 1e-3) / 1e9;
    printf("Time_ato:     %f ms  %f GB/s\n", time_ato, gbps_ato);

    float gbps_tre = 2.0 * bytes / (time_tre * 1e-3) / 1e9;
    printf("Time_tre:     %f ms  %f GB/s\n", time_tre, gbps_tre);

    float gbps_tre_seq = 2.0 * bytes / (time_tre_seq * 1e-3) / 1e9;
    printf("Time_tre_seq: %f ms  %f GB/s\n", time_tre_seq, gbps_tre_seq);

    float gbps_dbl = 2.0 * bytes / (time_dbl * 1e-3) / 1e9;
    printf("Time_dbl:     %f ms  %f GB/s\n", time_dbl, gbps_dbl);

    float gbps_v5a = 2.0 * bytes / (time_v5a * 1e-3) / 1e9;
    printf("Time_v5a:     %f ms  %f GB/s\n", time_v5a, gbps_v5a);

    float gbps_v5b = 2.0 * bytes / (time_v5b * 1e-3) / 1e9;
    printf("Time_v5b:     %f ms  %f GB/s\n", time_v5b, gbps_v5b);

    free(h_in);
    free(h_in2);
    free(h_out_ato);
    free(h_out_tre);
    free(h_out_tre_seq);
    free(h_out_dbl);
    free(h_out_v5a);
    free(h_out_v5b);
    free(h_check);
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_in2));
    CUDA_CHECK(cudaFree(d_out));
}

int main(){
    run(1 << 24);
    run(1 << 18);
}