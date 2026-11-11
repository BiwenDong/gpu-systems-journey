%%writefile vec_add.cu
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

// ---------- 错误检查宏 ----------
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

// ---------- kernel ----------
__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
                // 越界检查：线程数通常比 n 多，多出来的线程不能干活
        c[i] = a[i] + b[i];

}

// ---------- 对一个大小 n 做完整测试，返回是否通过 ----------
bool run_test(int n) {
    size_t bytes = (size_t)n * sizeof(float);

    // 1. CPU 端准备数据
    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; i++) {
        h_a[i] = (float)(i % 1000) * 0.5f;
        h_b[i] = (float)(i % 777) * 0.25f;
        h_c[i] = -1.0f;   // 哨兵值：如果最后还是 -1，说明这个位置没被 GPU 写到
    }

    // 2. GPU 端分配内存
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // 3. CPU -> GPU
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c.data(), bytes, cudaMemcpyHostToDevice)); // 把哨兵也送上去

    // 4. 启动 kernel
    int threads = 256;
    int blocks = (n + threads - 1) / threads ;   // 向上取整
    vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());        // 查启动错误
    CUDA_CHECK(cudaDeviceSynchronize());   // 查执行错误

    // 5. GPU -> CPU
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // 6. 全量验证：每一个元素都和 CPU 结果比
    int bad = 0;
    for (int i = 0; i < n; i++) {
        float expected = h_a[i] + h_b[i];
        if (fabsf(h_c[i] - expected) > 1e-5f) {
            if (bad < 5) {  // 只打印前 5 个错误，免得刷屏
                printf("  MISMATCH at i=%d: gpu=%f, cpu=%f\n", i, h_c[i], expected);
            }
            bad++;
        }
    }

    // 7. 释放
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    printf("n=%-10d blocks=%-8d %s\n", n, blocks, bad == 0 ? "PASS" : "FAIL");
    return bad == 0;
}

int main() {
    int sizes[] = {1, 2, 31, 32, 33, 255, 256, 257, 1000,
                   1 << 20, (1 << 20) + 1, 10000019};
    bool all_ok = true;
    for (int n : sizes) {
        all_ok = run_test(n) && all_ok;
    }
    printf(all_ok ? "\nALL TESTS PASSED\n" : "\nSOME TESTS FAILED\n");
    return all_ok ? 0 : 1;
}

