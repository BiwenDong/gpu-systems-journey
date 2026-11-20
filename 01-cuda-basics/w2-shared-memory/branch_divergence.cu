%%writefile branch_divergence.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

// 这里放你的 CUDA 代码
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


__device__ void body1(float v, float* out, int tid){
    for(int i=0;i<4096;i++){
        v= v * 1.0001f + 0.5f;
    }
    out[tid] = v;
}
__device__ void body2(float v, float* out, int tid){
    for(int i=0;i<4096;i++){
        v = v * 0.9999f + 0.3f;
    }
    out[tid] = v;
}

__global__ void FMA1(const float* in, float* out, int size){
    int tid = blockIdx.x*blockDim.x+threadIdx.x;
    float v = tid;
    if (tid<size){
        body1(v, out, tid); 
    }
}
__global__ void FMA2(const float* in, float* out, int size){
    int tid = blockIdx.x*blockDim.x+threadIdx.x;
    float v = tid;
    if (tid<size){
        if(tid%2==0){
            body1(v, out, tid);
        }else{
            body2(v, out, tid);
        }
    }
}
__global__ void FMA3(const float* in, float* out, int size){
    int tid = blockIdx.x*blockDim.x+threadIdx.x;
    float v = tid;
    if (tid<size){
        if((tid/32)%2==0){
            body1(v, out, tid);
        }else{
            body2(v, out, tid);
        }
    }
}
__global__ void FMA4(const float* in, float* out, int size){
    int tid = blockIdx.x*blockDim.x+threadIdx.x;
    float v = tid;
    if (tid<size){
        if(tid%2==0){
            body1(v, out, tid);
        }
    }
}

typedef void (*KernelFn)(const float*, float*, int);
float time_kernel(KernelFn k, int blocks, int threads,
                  const float* d_in, float* d_out, int size, int repeat) {
    cudaEvent_t w0, w1;
    CUDA_CHECK(cudaEventCreate(&w0));
    CUDA_CHECK(cudaEventCreate(&w1));
    // 1. warmup：先 launch 几次，然后 cudaDeviceSynchronize()
    float warmMs = 0;
    cudaEventRecord(w0);
    while (warmMs < 200.0f) { 
        k<<<blocks, threads>>>(d_in, d_out, size);
        cudaEventRecord(w1); 
        cudaEventSynchronize(w1);
        cudaEventElapsedTime(&warmMs, w0, w1);
    }

    // 2. record start → 循环 launch repeat 次 → record stop
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeat; ++i) k<<<blocks, threads>>>(d_in, d_out, size);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    // 3. 返回 ms / repeat
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / repeat;
}


int main(){
    int size = 1024*1024;
    float *h_in = (float*)malloc(size*sizeof(float));
    float *h_out1 = (float*)malloc(size*sizeof(float));
    float *h_out2 = (float*)malloc(size*sizeof(float));
    float *h_out3 = (float*)malloc(size*sizeof(float));
    float *h_out4 = (float*)malloc(size*sizeof(float));

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, size*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, size*sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in, size*sizeof(float), cudaMemcpyHostToDevice));
    int threads = 256;
    int blocks = (size+threads-1)/threads;

    std::vector<float> times;
    for (int i = 0; i < 3; i++) {
        float time = time_kernel(FMA1, blocks, threads,d_in, d_out, size, 20);
        printf("%d,A,%f\n", i, time);
        times.push_back(time);
    }
    std::sort(times.begin(), times.end());
    float ms = times[1];

    std::vector<float> times2;
    for(int i = 0; i < 3; i++) {
        float time = time_kernel(FMA2, blocks, threads,d_in, d_out, size, 20);
        times2.push_back(time);
    }
    std::sort(times2.begin(), times2.end());
    float ms2 = times2[1];

    std::vector<float> times3;
    for(int i = 0; i < 3; i++) {
        float time = time_kernel(FMA3, blocks, threads,d_in, d_out, size, 20);
        times3.push_back(time);
    }
    std::sort(times3.begin(), times3.end());
    float ms3 = times3[1];

    std::vector<float> times4;
    for(int i = 0; i < 3; i++) {
        float time = time_kernel(FMA4, blocks, threads,d_in, d_out, size, 20);
        times4.push_back(time);
    }
    std::sort(times4.begin(), times4.end());
    float ms4 = times4[1];

    printf("FMA1 time: %f ms\n", ms);
    printf("FMA2 time: %f ms\n", ms2);
    printf("FMA3 time: %f ms\n", ms3);
    printf("FMA4 time: %f ms\n", ms4);


    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    free(h_in);
    free(h_out1);
    free(h_out2);
    free(h_out3);
    free(h_out4);



}


//T4 GPU:

// /content# ./branch_divergence
// 0,A,1.319219
// 1,A,1.152936
// 2,A,1.152874
// FMA1 time: 1.152936 ms
// FMA2 time: 2.211653 ms
// FMA3 time: 1.183437 ms
// FMA4 time: 1.078278 ms
// /content# 
// [0] 0:./branch_divergence