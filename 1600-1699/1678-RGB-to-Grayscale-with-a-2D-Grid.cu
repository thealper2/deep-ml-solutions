#include <cuda_runtime.h>

__global__ void rgb_to_gray_kernel(const unsigned char* rgb, unsigned char* gray, int width, int height) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= width || r >= height) {
        return;
    }

    int pix = r * width + c;
    int base = 3 * pix;
    int R = rgb[base + 0];
    int G = rgb[base + 1];
    int B = rgb[base + 2];
    gray[pix] = (unsigned char)((77 * R + 150 * G + 29 * B + 128) >> 8);
}

void rgb_to_gray(const unsigned char* rgb, unsigned char* gray, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }

    unsigned char* d_rgb = nullptr;
    unsigned char* d_gray = nullptr;

    cudaMalloc((void**)&d_rgb, (long)width * height * 3 * sizeof(unsigned char));
    cudaMalloc((void**)&d_gray, (long)width * height * sizeof(unsigned char));

    cudaMemcpy(d_rgb, rgb, (long)width * height * 3 * sizeof(unsigned char), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    rgb_to_gray_kernel<<<grid, block>>>(d_rgb, d_gray, width, height);

    cudaDeviceSynchronize();

    cudaMemcpy(gray, d_gray, (long)width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    cudaFree(d_rgb);
    cudaFree(d_gray);
}