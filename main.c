#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <unistd.h>
#include <math.h>
#include <string.h>

#include "gs_defs.h"

static volatile int keep_running = 1;

void sig_handler(int signo) {
    if (signo == SIGINT) {
        printf("\nStopping loop...\n");
        keep_running = 0;
    }
}

// Generate some dummy intensity patterns (e.g. circle, square)
void generate_dummy_data(GSContext *ctx) {
    ctx->images = (double**)malloc(ctx->num_images * sizeof(double*));
    int size = ctx->width * ctx->height;

    for (int k = 0; k < ctx->num_images; ++k) {
        ctx->images[k] = (double*)malloc(size * sizeof(double));

        // Image 0: Circle
        // Image 1: Square
        // Image 2: Gaussian...

        double cx = ctx->width / 2.0;
        double cy = ctx->height / 2.0;
        double radius = ctx->width / 4.0;

        for (int y = 0; y < ctx->height; ++y) {
            for (int x = 0; x < ctx->width; ++x) {
                int idx = y * ctx->width + x;
                double val = 0.0;

                if (k % 2 == 0) {
                    // Circle
                    double dx = x - cx;
                    double dy = y - cy;
                    if (dx*dx + dy*dy < radius*radius) val = 1.0;
                } else {
                    // Square
                    if (abs(x - cx) < radius && abs(y - cy) < radius) val = 1.0;
                }

                ctx->images[k][idx] = val;
            }
        }
    }
}

int main(int argc, char **argv) {
    // Setup signal handler
    signal(SIGINT, sig_handler);

    // Configuration
    int width = 256;
    int height = 256;
    int num_images = 2; // Default 2 planes for standard GS

    printf("Gerchberg-Saxton Algorithm Loop\n");
    printf("Dimensions: %dx%d, Planes: %d\n", width, height, num_images);

    // Initialize context
    GSContext ctx;
    ctx.width = width;
    ctx.height = height;
    ctx.num_images = num_images;
    ctx.use_gpu = false;

    // Generate data
    generate_dummy_data(&ctx);

    // Check GPU availability
#ifdef USE_GPU
    int deviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    if (error == cudaSuccess && deviceCount > 0) {
        printf("GPU detected. Using CUDA.\n");
        ctx.use_gpu = true;
    } else {
        printf("GPU not found or error. Fallback to CPU.\n");
    }
#else
    printf("Compiled without GPU support. Using CPU.\n");
#endif

    // Initialization
    // We always init CPU side wavefront first for seeding
    gs_cpu_init(&ctx);

#ifdef USE_GPU
    if (ctx.use_gpu) {
        gs_gpu_init(&ctx);
    }
#endif

    printf("Starting loop. Press Ctrl+C to stop and save result.\n");

    // Use unsigned long long for step count to avoid overflow, though in practice it takes ages.
    // Also use step_mod for the modulo arithmetic to avoid potential issues.
    unsigned long long step = 0;
    while (keep_running) {
        // We only pass the step index needed for logic (even/odd/modulo)
        // Since the function takes int step_idx, we should pass (int)(step % (2*num_images))
        // Actually, just passing step is fine if we cast, but to be perfectly safe against overflow inside the function:
        // The function uses `step_idx % num_images` and `step_idx % 2`.
        // So passing `step % (2 * ctx.num_images)` preserves all necessary info and keeps it small.

        int safe_step_idx = (int)(step % (2 * ctx.num_images));

        if (ctx.use_gpu) {
#ifdef USE_GPU
            gs_gpu_step(&ctx, safe_step_idx);
#endif
        } else {
            gs_cpu_step(&ctx, safe_step_idx);
        }

        step++;
        if (step % 100 == 0) {
            printf("\rStep %llu", step);
            fflush(stdout);
        }

        // Optional: slow down for visualization if this were a GUI app
        // usleep(1000);
    }

    printf("\nLoop stopped at step %llu.\n", step);

    // Retrieve result
    fftw_complex *result = fftw_alloc_complex(width * height);
    if (ctx.use_gpu) {
#ifdef USE_GPU
        gs_gpu_get_result(&ctx, result);
#endif
    } else {
        gs_cpu_get_result(&ctx, result);
    }

    // Save result or process it (e.g. save phase to file)
    // Here we just print the center value as proof
    int center = (height/2) * width + (width/2);
    printf("Center pixel value: %f + %fi\n", creal(result[center]), cimag(result[center]));

    // Cleanup
    fftw_free(result);
    gs_cpu_cleanup(&ctx);
#ifdef USE_GPU
    if (ctx.use_gpu) {
        gs_gpu_cleanup(&ctx);
    }
#endif

    for(int i=0; i<num_images; ++i) free(ctx.images[i]);
    free(ctx.images);

    return 0;
}
