#include <cstdio>
#include <cstdlib>
#include <cmath>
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

__global__ void vecAdd(const float* a, const float* b, float* c, int row, int col) {
  int x= blockDim.x *blockIdx.x+threadIdx.x;
  int y= blockDim.y *blockIdx.y+threadIdx.y;
  int index = y*col+x;
  if(x<col && y<row ){
    c[index]=a[index]+b[index];

  }

}

int main() {
    int row = 1000;
    int col = 777;
    size_t bytes =  row * col * sizeof(float);

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);
    for (int i = 0; i < row*col; i++) { h_a[i] = i; h_b[i] = 2*i; }


    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int x=32;
    int y=8;
    dim3 block(x,y);
    dim3 grid((col+x-1)/x, (row+y-1)/y);
    vecAdd<<<grid, block>>>(d_a, d_b, d_c, row, col);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for(int i=0;i<row*col; i++){
      float expect=h_a[i]+h_b[i];
      if(fabsf(h_c[i] - expect)> 1e-5f){
          if (errors < 10)
           printf("  MISMATCH at i=%d: gpu=%f, cpu=%f\n", i, h_c[i], expect);
        errors++;
      }
    }
    printf("mismatches: %d\n", errors);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a); free(h_b); free(h_c);
    return 0;
}