#ifndef GS_DEFS_H
#define GS_DEFS_H

#include <stdlib.h>
#include <stdbool.h>
#include <complex.h>
#include <fftw3.h>

#ifdef USE_GPU
#include <cuda_runtime.h>
#include <cufft.h>
#endif

// Structure to hold the simulation state
typedef struct {
    int width;
    int height;
    int num_images;

    // CPU resources
    double **images;          // Array of pointers to intensity images (N x (width*height))
    fftw_complex *wavefront;  // Current wavefront (width*height)
    fftw_plan forward_plan;
    fftw_plan backward_plan;

    // GPU resources
#ifdef USE_GPU
    double **d_images;            // Array of pointers on device
    double *d_images_flat;        // Contiguous block for all images (optional optimization)
    cufftDoubleComplex *d_wavefront;
    cufftHandle gpu_plan;
    bool use_gpu;
#else
    bool use_gpu; // Always false if not compiled with GPU support
#endif

} GSContext;

// Function prototypes

// CPU functions
void gs_cpu_init(GSContext *ctx);
void gs_cpu_step(GSContext *ctx, int step_idx); // Perform one propagation step
void gs_cpu_cleanup(GSContext *ctx);
void gs_cpu_get_result(GSContext *ctx, fftw_complex *output); // Copy result to output buffer

// GPU functions
#ifdef USE_GPU
void gs_gpu_init(GSContext *ctx);
void gs_gpu_step(GSContext *ctx, int step_idx);
void gs_gpu_cleanup(GSContext *ctx);
void gs_gpu_get_result(GSContext *ctx, fftw_complex *output);
#endif

// Common utils
void generate_dummy_data(GSContext *ctx);

#endif // GS_DEFS_H
