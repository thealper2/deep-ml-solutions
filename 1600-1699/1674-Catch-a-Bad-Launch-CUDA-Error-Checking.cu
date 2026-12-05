#include <cuda_runtime.h>

__global__ void fill_half_index_kernel(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = 0.5f * i;
    }
}

int fill_half_index(float* out, int n, int threads) {
    if (n == 0) {
        return cudaSuccess;
    }

    if (threads <= 0) {
        return (int)cudaErrorInvalidConfiguration;
    }

    float* d_out = nullptr;
    cudaError_t err = cudaMalloc((void**)&d_out, n * sizeof(float));
    if (err != cudaSuccess) {
        return (int)err;
    }

    int blocks = (n + threads - 1) / threads;
    fill_half_index_kernel<<<blocks, threads>>>(d_out, n);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_out);
        return (int)err;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_out);
        return (int)err;
    }

    err = cudaMemcpy(out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        cudaFree(d_out);
        return (int)err;
    }

    cudaFree(d_out);
    return cudaSuccess;
}

