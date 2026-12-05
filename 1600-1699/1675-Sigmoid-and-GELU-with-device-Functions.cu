#include <cuda_runtime.h>
#include <math.h>

__device__ float sigmoid_f(float v) {
    return 1.0f / (1.0f + expf(-v));
}


__device__ float gelu_f(float v) {
    return 0.5f * v * (1.0f + tanhf(sqrtf(2.0f / 3.14159265358979323846f) * (v + 0.044715f * v * v * v)));
}


__global__ void activations_kernel(const float* x, float* sig, float* gelu, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        sig[i] = sigmoid_f(v);
        gelu[i] = gelu_f(v);
    }
}


void activations(const float* x, float* sig, float* gelu, int n) {
    if (n <= 0) {
        return;
    }

    float* d_x = nullptr;
    float* d_sig = nullptr;
    float* d_gelu = nullptr;

    cudaMalloc((void**)&d_x, n * sizeof(float));
    cudaMalloc((void**)&d_sig, n * sizeof(float));
    cudaMalloc((void**)&d_gelu, n * sizeof(float));

    cudaMemcpy(d_x, x, n * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    activations_kernel<<<blocks, threads>>>(d_x, d_sig, d_gelu, n);

    cudaDeviceSynchronize();

    cudaMemcpy(sig, d_sig, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gelu, d_gelu, n * sizeof(float), cudaMemcpyDeviceToHost);
    
    cudaFree(d_x);
    cudaFree(d_sig);
    cudaFree(d_gelu);
}