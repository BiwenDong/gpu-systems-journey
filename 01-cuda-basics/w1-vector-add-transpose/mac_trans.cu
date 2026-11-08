%%writefile mac_Trans.cu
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

__global__ void vecTrans(const float* a, float* b,int row, int col) {
  int x= blockDim.x *blockIdx.x+threadIdx.x;
  int y= blockDim.y *blockIdx.y+threadIdx.y;
  int index_read = y*col+x;
  int index_write = x*row+y;
  if(x<col && y<row ){
    b[index_write]=a[index_read];
  }

}

int main() {
    int row = 1000;
    int col = 777;
    size_t bytes =  row * col * sizeof(float);

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    for(int i=0;i<row*col;i++){
      h_a[i]=i;
    }

    float *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));

    int x=32;
    int y=8;
    dim3 block(x,y);
    dim3 grid((x+col-1)/x, (y+row-1)/y);
    vecTrans<<<grid, block>>>(d_a, d_b, row, col);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_b,d_b,bytes,cudaMemcpyDeviceToHost));


    float *check = (float*)malloc(bytes);
    for(int i=0;i<row;i++){
      for(int j=0;j<col;j++){
        check[j*row+i]=h_a[i*col+j];

      }
    }

  int errors =0;
    for(int i=0;i<row*col;i++){
        if(fabsf( h_b[i]- check[i])> 1e-5f){
          if (errors < 10){
            printf("  MISMATCH at i=%d: gpu=%f, cpu=%f\n", i, h_b[i], check[i]);

          }
          errors++;
        }
    }
    printf("mismatches: %d\n", errors);


    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    free(h_a); free(h_b); free(check);
    return 0;


}



