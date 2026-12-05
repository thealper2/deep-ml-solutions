#include <cuda_runtime.h>

__global__ void matvec_kernel(const float* A, const float* x, float* y, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        float acc = 0.0f;
        const float* row = A + (long)i * N;
        for (int j = 0; j < N; ++j) {
            acc += row[j] * x[j];
        }
        y[i] = acc;
    }
}


void matvec(const float* A, const float* x , float* y, int M, int N) {
    if (M <= 0 || N <= 0) {
        return;
    }

    float* d_A = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;

    cudaMalloc((void**)&d_A, (long)M * N * sizeof(float));
    cudaMalloc((void**)&d_x, N * sizeof(float));
    cudaMalloc((void**)&d_y, M * sizeof(float));

    cudaMemcpy(d_A, A, (long)M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, N * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (M + threads - 1) / threads;
    matvec_kernel<<<blocks, threads>>>(d_A, d_x, d_y, M, N);

    cudaDeviceSynchronize();

    cudaMemcpy(y, d_y, M * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_x);
    cudaFree(d_y);
}