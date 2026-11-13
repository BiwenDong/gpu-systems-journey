// 项目：RGB → 灰度
// 目标
// 输入一张 W×H 的 RGB 图（uchar3，每像素 3 字节），输出 W×H 的灰度图（unsigned char，每像素 1 字节）：
// gray = 0.299·R + 0.587·G + 0.114·B
// 图片先用随机数生成，不用读文件，这样可以专心在 kernel 和带宽上。尺寸用 1920×1080、3840×2160、7680×4320 三种。宽度最好再加一个不整齐的，比如 1999×1111，用来测边界。
// 步骤
// CPU 参考版本：写一个 CPU 函数，作为对照的标准答案。
// GPU kernel：2D grid，每个线程处理一个像素，记得 bounds check。
// 校验：GPU 结果和 CPU 逐像素比较，统计 mismatch 的个数。
// 计时：cudaEvent 加 warmup，每种尺寸配 block (32,8) 和 (16,16) 两种形状，算出有效带宽：
//    有效带宽 = W × H × (3 + 1) 字节 / kernel 时间
// 每个像素读 3 字节、写 1 字节。
// 5. 对比：和你测过的 T4 D2D（~240 GB/s）以及 vec add（~263 GB/s）放在一起比.
//%%writefile rgb2gray.cu
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <cuda_runtime.h>
#include <cstdint>


#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err__ = (call);                                            \
    if (err__ != cudaSuccess) {                                            \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
              cudaGetErrorString(err__));                                  \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)


struct pixel {
  unsigned char r, g, b;
};

__global__ void rgb2grayKernel(const pixel* original, unsigned char* gray, int row, int col) {
  int x= blockDim.x *blockIdx.x+threadIdx.x;
  int y= blockDim.y *blockIdx.y+threadIdx.y;
  if(x<col && y<row ){
    int index = y*col+x;
    pixel p = original[index];
    gray[index] = (unsigned char)((299u * p.r + 587u * p.g + 114u * p.b + 500u) / 1000u);
  }
}



// 4 像素打包处理，减少内存访问次数（Claude 优化版）
__host__ __device__ inline unsigned gray1(unsigned r, unsigned g, unsigned b) {
    return (299u * r + 587u * g + 114u * b + 500u) / 1000u;
}

__global__ void rgb2gray4(const unsigned char* in, unsigned char* out, size_t n) {
    size_t t  = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t p0 = t * 4;
    if (p0 + 3 < n) {
        const uint32_t* in32 = reinterpret_cast<const uint32_t*>(in) + t * 3;
        uint32_t w0 = in32[0], w1 = in32[1], w2 = in32[2];
        // 小端：w0 = r0 g0 b0 r1 | w1 = g1 b1 r2 g2 | w2 = b2 r3 g3 b3
        uint32_t o =  gray1(w0 & 0xff, (w0 >> 8) & 0xff, (w0 >> 16) & 0xff)
                   | (gray1(w0 >> 24, w1 & 0xff, (w1 >> 8) & 0xff)          << 8)
                   | (gray1((w1 >> 16) & 0xff, w1 >> 24, w2 & 0xff)         << 16)
                   | (gray1((w2 >> 8) & 0xff, (w2 >> 16) & 0xff, w2 >> 24)  << 24);
        reinterpret_cast<uint32_t*>(out)[t] = o;
    } else {
        for (size_t p = p0; p < n; p++)          // 尾巴：n 不是 4 的倍数时
            out[p] = gray1(in[3*p], in[3*p+1], in[3*p+2]);
    }
}
// 启动：size_t threads = (n + 3) / 4;
// rgb2gray4<<<(threads + 255) / 256, 256>>>((const unsigned char*)d_original, d_gray, n);

//参数：x, y, row, col, 
static void GPU_run(int row, int col, int block_x, int block_y, 
    const std::vector<pixel>& h_original, std::vector<unsigned char>& h_gpu_gray,
     float& ms, double& gbps,
    float& ms_optimized, double& gbps_optimized) {
    //算出数据大小，声明变量，分配CPU内存
    size_t size = row * col;

    //添加计时器事件
    cudaEvent_t start, stop, start_optimized, stop_optimized;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&start_optimized));
    CUDA_CHECK(cudaEventCreate(&stop_optimized));

    //分配GPU内存
    pixel *d_original = nullptr;
    unsigned char *d_gray = nullptr;
    CUDA_CHECK(cudaMalloc(&d_original, size * sizeof(pixel)));
    CUDA_CHECK(cudaMalloc(&d_gray, size * sizeof(unsigned char)));

    //CPU原始数据拷贝到GPU
    CUDA_CHECK(cudaMemcpy(d_original, h_original.data(), size * sizeof(pixel), cudaMemcpyHostToDevice));

    //设置block和grid
    dim3 block(block_x, block_y);
    dim3 grid((col+block.x-1)/block.x, (row+block.y-1)/block.y);
    //启动kernel
    rgb2grayKernel<<<grid, block>>>(d_original, d_gray, row, col);

    size_t threads = (size + 3) / 4;
    unsigned blocks = (threads + 255) / 256;
    rgb2gray4<<<blocks, 256>>>((const unsigned char*)d_original, d_gray, size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());


    /********************开始测试时间********************** */
    //warmup
    for (int w = 0; w < 3; w++)
        rgb2grayKernel<<<grid, block>>>(d_original, d_gray, row, col);
    CUDA_CHECK(cudaGetLastError());


    for (int r = 0; r < 3; r++)
        rgb2gray4<<<blocks, 256>>>((const unsigned char*)d_original, d_gray, size);
    CUDA_CHECK(cudaDeviceSynchronize());

    //计时
    int REPEAT = 20;
    CUDA_CHECK(cudaEventRecord(start));
    for (int r = 0; r < REPEAT; r++)
        rgb2grayKernel<<<grid, block>>>(d_original, d_gray, row, col);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));


    int REPEAT2 = 20;
    CUDA_CHECK(cudaEventRecord(start_optimized));
    for (int r = 0; r < REPEAT2; r++)
        rgb2gray4<<<blocks, 256>>>((const unsigned char*)d_original, d_gray, size);
    CUDA_CHECK(cudaEventRecord(stop_optimized));
    CUDA_CHECK(cudaEventSynchronize(stop_optimized));

    //计算平均时间
    ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= REPEAT;

    ms_optimized = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_optimized, start_optimized, stop_optimized));
    ms_optimized /= REPEAT2;


    //计算有效带宽
    gbps = (double)size * 4 / (ms * 1e6);   // 字节 / (ms·1e6) = GB/s
    gbps_optimized = (double)size * 4 / (ms_optimized * 1e6);   // 字节 / (ms·1e6) = GB/s

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start_optimized));
    CUDA_CHECK(cudaEventDestroy(stop_optimized));


    //GPU结果拷贝回CPU
    CUDA_CHECK(cudaMemcpy(h_gpu_gray.data(), d_gray, size * sizeof(unsigned char), cudaMemcpyDeviceToHost));

    //free内存
    CUDA_CHECK(cudaFree(d_original));
    CUDA_CHECK(cudaFree(d_gray));

}

static void CPU_run(int row, int col, const std::vector<pixel>& h_original, std::vector<unsigned char>& h_cpu_gray) {
    for (int i = 0; i < row; ++i) {
        for (int j = 0; j < col; ++j) {
            size_t index = (size_t)i * col + j;
            pixel p = h_original[index];
            h_cpu_gray[index] = (unsigned char)((299u * p.r + 587u * p.g + 114u * p.b + 500u) / 1000u);
        }
    }
}

int main(){
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s, SMs: %d\n", prop.name, prop.multiProcessorCount);

    int sizes[4][2] = {{1920,1080},{3840,2160},{7680,4320},{1999,1111}};

    int block_sizes[2][2] = {{32,8},{16,16}};

    for (int i = 0; i < 4; i++) {
        std::vector<pixel> h_original(sizes[i][0] * sizes[i][1]);
        for (auto& p : h_original) {
            p.r = rand() % 256;
            p.g = rand() % 256;
            p.b = rand() % 256;
        }
        std::vector<unsigned char> h_cpu_gray(sizes[i][0] * sizes[i][1]);
        CPU_run(sizes[i][1], sizes[i][0], h_original, h_cpu_gray);

        for (int j = 0; j < 2; j++) {
            std::vector<unsigned char> h_gpu_gray(sizes[i][0] * sizes[i][1]);
            float ms;
            double gbps;
            float ms_optimized;
            double gbps_optimized;
            GPU_run(sizes[i][1], sizes[i][0], block_sizes[j][0], block_sizes[j][1], h_original, h_gpu_gray, ms, gbps, ms_optimized, gbps_optimized);
            int errors = 0;
            for (size_t k = 0; k < sizes[i][0] * sizes[i][1]; k++) {
                if (h_gpu_gray[k] != h_cpu_gray[k]) {
                    if (errors < 10) {
                        printf("  MISMATCH at i=%zu: gpu=%d, cpu=%d\n", k, h_gpu_gray[k], h_cpu_gray[k]);
                    }
                    errors++;
                }
            }
            printf("%5dx%-5d block(%2d,%2d)  errors=%d\n", sizes[i][0], sizes[i][1], block_sizes[j][0], block_sizes[j][1], errors);
            printf("    kernel %.3f ms, %.1f GB/s\n", ms, gbps);
            printf("    kernel optimized %.3f ms, %.1f GB/s\n", ms_optimized, gbps_optimized);

        }
    }
}

// /content# ./rgb2gray                                  
// Device: Tesla T4, SMs: 40
//  1920x1080  block(32, 8)  errors=0
//     kernel 0.065 ms, 128.1 GB/s
//  1920x1080  block(16,16)  errors=0
//     kernel 0.072 ms, 115.6 GB/s
//  3840x2160  block(32, 8)  errors=0
//     kernel 0.283 ms, 117.1 GB/s
//  3840x2160  block(16,16)  errors=0
//     kernel 0.318 ms, 104.2 GB/s
//  7680x4320  block(32, 8)  errors=0
//     kernel 1.137 ms, 116.8 GB/s
//  7680x4320  block(16,16)  errors=0
//     kernel 1.272 ms, 104.3 GB/s
//  1999x1111  block(32, 8)  errors=0
//     kernel 0.077 ms, 115.3 GB/s
//  1999x1111  block(16,16)  errors=0
//     kernel 0.083 ms, 106.7 GB/s





// /content# ./rgb2gray
// Device: Tesla T4, SMs: 40
//  1920x1080  block(32, 8)  errors=0
//     kernel 0.065 ms, 127.5 GB/s
//     kernel optimized 0.035 ms, 236.8 GB/s
//  1920x1080  block(16,16)  errors=0
//     kernel 0.072 ms, 115.2 GB/s
//     kernel optimized 0.035 ms, 238.9 GB/s
//  3840x2160  block(32, 8)  errors=0
//     kernel 0.277 ms, 119.8 GB/s
//     kernel optimized 0.127 ms, 261.0 GB/s
//  3840x2160  block(16,16)  errors=0
//     kernel 0.309 ms, 107.5 GB/s
//     kernel optimized 0.127 ms, 261.3 GB/s
//  7680x4320  block(32, 8)  errors=0
//     kernel 1.137 ms, 116.7 GB/s
//     kernel optimized 0.494 ms, 268.7 GB/s
//  7680x4320  block(16,16)  errors=0
//     kernel 1.272 ms, 104.3 GB/s
//     kernel optimized 0.494 ms, 268.7 GB/s
//  1999x1111  block(32, 8)  errors=0
//     kernel 0.082 ms, 108.4 GB/s
//     kernel optimized 0.038 ms, 233.5 GB/s
//  1999x1111  block(16,16)  errors=0
//     kernel 0.089 ms, 99.7 GB/s
//     kernel optimized 0.038 ms, 233.2 GB/s
// /content# 
// [0] 0:./rgb2gray* "033dce740b9b" 03:48 13-Nov-26