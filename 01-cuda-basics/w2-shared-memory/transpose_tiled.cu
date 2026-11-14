#define TILE 32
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

__global__ void transpose_tiled(const float* in, float* out, int rows, int cols)
{
    __shared__ float tile[TILE][TILE];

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

int main(){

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
    int y=32;
    dim3 block(TILE, TILE);
    dim3 grid((col + TILE - 1) / TILE, (row + TILE - 1) / TILE);
    transpose_tiled<<<grid, block>>>(d_a, d_b, row, col);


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