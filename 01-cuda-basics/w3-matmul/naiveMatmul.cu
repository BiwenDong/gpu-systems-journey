// Naive SGEMM: C = A * B
// A: M x K, B: K x N, C: M x N, 全部 row-major
// 每个线程计算 C 的 1 个元素
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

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

__global__ void matmul_naive(const float* A, const float* B, float* C,
                             int M, int N, int K)
{
    // x 方向对应 C 的列，y 方向对应 C 的行
    // 这样同一个 warp 里相邻线程读 B 的相邻列、写 C 的相邻列 -> 合并访存
    int col = blockIdx.x * blockDim.x + threadIdx.x;   // [0, N)
    int row = blockIdx.y * blockDim.y + threadIdx.y;   // [0, M)
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

// CPU 参考：double 累加，每一项先把 a、b 转成 double 再相乘
void matmul_cpu(const float* A, const float* B, double* C, int M, int N, int K)
{
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double)A[i * K + k] * (double)B[k * N + j];
            C[i * N + j] = acc;
        }
}

int main(int argc, char** argv)
{
    int M = 1003, N = 777, K = 333;
    if (argc == 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    }
    printf("M=%d N=%d K=%d\n", M, N, K);

    size_t sizeA = (size_t)M * K;
    size_t sizeB = (size_t)K * N;
    size_t sizeC = (size_t)M * N;

    std::vector<float> hA(sizeA), hB(sizeB), hC(sizeC);
    std::vector<double> hRef(sizeC);

    // A、B 随机初始化到 [0, 1)
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (auto& x : hA) x = dist(rng);
    for (auto& x : hB) x = dist(rng);

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, sizeC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), sizeA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), sizeB * sizeof(float), cudaMemcpyHostToDevice));
    // 先填 NaN：如果有元素没被写到，验证一定会 FAIL
    CUDA_CHECK(cudaMemset(dC, 0xFF, sizeC * sizeof(float)));

    dim3 block(32, 8);
    dim3 grid((N + block.x - 1) / block.x,    // 列方向向上取整
              (M + block.y - 1) / block.y);   // 行方向向上取整
    printf("grid=(%u,%u) block=(%u,%u)\n", grid.x, grid.y, block.x, block.y);

    matmul_naive<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost));

    matmul_cpu(hA.data(), hB.data(), hRef.data(), M, N, K);

    // 逐元素 relerr = |gpu - ref| / |ref|，取最大值
    // 输入都在 [0,1)，ref >= 0；分母加下限防止除 0
    double maxRel = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < sizeC; ++i) {
        double ref = hRef[i];
        double rel = fabs((double)hC[i] - ref) / fmax(fabs(ref), 1e-12);
        if (!(rel <= maxRel)) {           // 这样写能让 NaN 也被抓到
            maxRel = rel;
            worst = i;
            if (std::isnan(rel)) break;
        }
    }
    const double tol = 1e-4;
    bool pass = maxRel <= tol;
    printf("max relerr = %.3e at (row=%zu, col=%zu): gpu=%.6f ref=%.6f\n",
           maxRel, worst / N, worst % N, hC[worst], hRef[worst]);
    printf("%s (tol=%.0e)\n", pass ? "PASS" : "FAIL", tol);

    // ---------------- 计时 ----------------
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // warmup：连续 launch 约 200 ms，让 GPU 升到稳定频率
    {
        float elapsed = 0.0f;
        CUDA_CHECK(cudaEventRecord(start));
        while (elapsed < 200.0f) {
            for (int i = 0; i < 10; ++i)
                matmul_naive<<<grid, block>>>(dA, dB, dC, M, N, K);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 3 遍，每遍连续 launch REPEAT 次，取单次时间的 median
    const int REPEAT = 20;
    const int ROUNDS = 3;
    float ms[ROUNDS];
    for (int r = 0; r < ROUNDS; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < REPEAT; ++i)
            matmul_naive<<<grid, block>>>(dA, dB, dC, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());
        float total = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total, start, stop));
        ms[r] = total / REPEAT;
        printf("round %d: %.4f ms\n", r, ms[r]);
    }
    std::sort(ms, ms + ROUNDS);
    double t = ms[ROUNDS / 2] * 1e-3;   // median，单位：秒

    // GFLOPS = 2·M·N·K / t / 1e9
    double flop = 2.0 * M * N * K;
    double gflops = flop / t / 1e9;
    // 有效带宽：按最少访存量算（A、B 各读一次，C 写一次）
    double bytes = (double)sizeof(float) * ((double)M * K + (double)K * N + (double)M * N);
    double gbps = bytes / t / 1e9;
    printf("median time = %.4f ms\n", t * 1e3);
    printf("GFLOPS = %.1f\n", gflops);
    printf("eff BW = %.1f GB/s\n", gbps);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return pass ? 0 : 1;
}
// PS C:\Users\Dong\Workspace\Learning\gpu-systems-journey\01-cuda-basics\w3-matmul> .\naiveMatmul.exe
// M=1003 N=777 K=333
// grid=(25,126) block=(32,8)
// max relerr = 1.533e-06 at (row=862, col=294): gpu=84.451782 ref=84.451653
// PASS (tol=1e-04)
// round 0: 0.2683 ms
// round 1: 0.3004 ms
// round 2: 0.2989 ms
// median time = 0.2989 ms
// GFLOPS = 1736.5
// eff BW = 18.4 GB/s
// PS C:\Users\Dong\Workspace\Learning\gpu-systems-journey\01-cuda-basics\w3-matmul>