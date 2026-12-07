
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


__global__ void atomicAddKernel(float* d_out, float* d_in, float* d_in2, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        atomicAdd(d_out, d_in[i]*d_in2[i]);
    }
}

float time_kernal(float* d_out, float* d_in, float* d_in2,float* result, int N, int REPEAT) {

    cudaEvent_t w0, w1;
    CUDA_CHECK(cudaEventCreate(&w0));
    CUDA_CHECK(cudaEventCreate(&w1));
    // 1. warmup：先 launch 几次，然后 cudaDeviceSynchronize()
    float warmMs = 0;
    cudaEventRecord(w0);
    while (warmMs < 200.0f) { 
        atomicAddKernel<<<(N + 255) / 256, 256>>>(d_out, d_in, d_in2, N);
        cudaEventRecord(w1); 
        cudaEventSynchronize(w1);
        cudaEventElapsedTime(&warmMs, w0, w1);
    }


    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));



    float totalms = 0;
    for (int i=0; i<REPEAT; i++) {

        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

        CUDA_CHECK(cudaEventRecord(start));
        atomicAddKernel<<<(N + 255) / 256, 256>>>(d_out, d_in, d_in2, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        totalms += milliseconds;
    }

    CUDA_CHECK(cudaMemcpy(result, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    float time = totalms / REPEAT;

    CUDA_CHECK(cudaEventDestroy(w0));
    CUDA_CHECK(cudaEventDestroy(w1));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return time;

}

int main(){
    const int N = 1<<24;
    size_t bytes = N * sizeof(float);

    float *h_in = (float*)malloc(bytes);
    float *h_in2 = (float*)malloc(bytes);
    float *h_check = (float*)malloc(sizeof(float));
    float *h_out = (float*)malloc(sizeof(float));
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


    float time = time_kernal(d_out, d_in, d_in2, h_out, N, 20);

    memset(h_check, 0, sizeof(float));
    double check = 0;
    for(int i=0; i<N; i++){
        *h_check += h_in[i]*h_in2[i];
        check += h_in[i]*h_in2[i];
    }

    if(fabs(check - *h_out) > 1e-5) {
        printf("Mismatch: CPU_f=%f,CPU_d=%lf, GPU=%f\n", *h_check, check, *h_out);
    } else {
        printf("Results match!\n");
    }

    float gbps = 2.0 * bytes / (time * 1e-3) / 1e9;
    printf("Time: %f ms\n", time);  
    printf("Throughput: %f GB/s\n", gbps);
    printf("Check: %f\n", *h_check);

    free(h_in);
    free(h_in2);
    free(h_out);
    free(h_check);
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_in2));
    CUDA_CHECK(cudaFree(d_out));
}


// /content# ./a.exe
// Mismatch: CPU_f=4100615.000000,CPU_d=4194424.978860, GPU=4100621.000000
// Time: 33.428074 ms
// Throughput: 4.015120 GB/s
// Check: 4100615.000000