#include "gs_defs.h"
#include <stdio.h>

#ifdef USE_GPU

// Kernel to enforce intensity constraint
__global__ void enforce_intensity_kernel(cufftDoubleComplex *wavefront, double *intensity, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        double target_amp = sqrt(intensity[idx]);
        double r = wavefront[idx].x;
        double im = wavefront[idx].y;
        double current_amp = sqrt(r*r + im*im);

        if (current_amp > 1e-9) {
            double scale = target_amp / current_amp;
            wavefront[idx].x *= scale;
            wavefront[idx].y *= scale;
        } else {
            wavefront[idx].x = target_amp;
            wavefront[idx].y = 0;
        }
    }
}

// Kernel to normalize (multiply by scalar)
__global__ void normalize_kernel(cufftDoubleComplex *wavefront, double scale, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        wavefront[idx].x *= scale;
        wavefront[idx].y *= scale;
    }
}

void gs_gpu_init(GSContext *ctx) {
    int size = ctx->width * ctx->height;
    size_t data_size = size * sizeof(cufftDoubleComplex);

    // Allocate GPU memory for wavefront
    cudaMalloc((void**)&ctx->d_wavefront, data_size);

    // Allocate GPU memory for images
    ctx->d_images = (double**)malloc(ctx->num_images * sizeof(double*));
    for (int i = 0; i < ctx->num_images; ++i) {
        cudaMalloc((void**)&ctx->d_images[i], size * sizeof(double));
        cudaMemcpy(ctx->d_images[i], ctx->images[i], size * sizeof(double), cudaMemcpyHostToDevice);
    }

    // Create cuFFT plan (2D)
    // cufftPlan2d(plan, nx, ny, type). Note nx is height (rows), ny is width (cols) usually in C row-major.
    cufftPlan2d(&ctx->gpu_plan, ctx->height, ctx->width, CUFFT_Z2Z);

    // Initialize wavefront
    // Copy initial state from CPU (which was initialized in main or gs_cpu_init part)
    cudaMemcpy(ctx->d_wavefront, ctx->wavefront, data_size, cudaMemcpyHostToDevice);
}

void gs_gpu_step(GSContext *ctx, int step_idx) {
    int size = ctx->width * ctx->height;
    int current_image_idx = step_idx % ctx->num_images;
    int threadsPerBlock = 256;
    int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;

    // 1. Enforce intensity
    enforce_intensity_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        ctx->d_wavefront,
        ctx->d_images[current_image_idx],
        size
    );
    cudaDeviceSynchronize();

    // 2. Propagate
    if (step_idx % 2 == 0) {
        cufftExecZ2Z(ctx->gpu_plan, ctx->d_wavefront, ctx->d_wavefront, CUFFT_FORWARD);
    } else {
        cufftExecZ2Z(ctx->gpu_plan, ctx->d_wavefront, ctx->d_wavefront, CUFFT_INVERSE);
        // Normalize
        double scale = 1.0 / size;
        normalize_kernel<<<blocksPerGrid, threadsPerBlock>>>(ctx->d_wavefront, scale, size);
        cudaDeviceSynchronize();
    }
}

void gs_gpu_cleanup(GSContext *ctx) {
    if (ctx->d_wavefront) cudaFree(ctx->d_wavefront);
    if (ctx->d_images) {
        for(int i=0; i<ctx->num_images; ++i) {
            cudaFree(ctx->d_images[i]);
        }
        free(ctx->d_images);
    }
    cufftDestroy(ctx->gpu_plan);
}

void gs_gpu_get_result(GSContext *ctx, fftw_complex *output) {
    int size = ctx->width * ctx->height;
    cudaMemcpy(output, ctx->d_wavefront, size * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost);
}

#endif
