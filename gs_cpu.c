#include "gs_defs.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

void gs_cpu_init(GSContext *ctx) {
    // Allocate wavefront
    ctx->wavefront = fftw_alloc_complex(ctx->width * ctx->height);

    // Create plans
    // Use 2D FFT plan for images
    ctx->forward_plan = fftw_plan_dft_2d(ctx->height, ctx->width, ctx->wavefront, ctx->wavefront, FFTW_FORWARD, FFTW_ESTIMATE);
    ctx->backward_plan = fftw_plan_dft_2d(ctx->height, ctx->width, ctx->wavefront, ctx->wavefront, FFTW_BACKWARD, FFTW_ESTIMATE);

    // Initialize wavefront with random phase and amplitude from first image
    srand(42);

    double *first_image = ctx->images[0];
    for (int i = 0; i < ctx->width * ctx->height; ++i) {
        double amp = sqrt(first_image[i]);
        double phase = ((double)rand() / RAND_MAX) * 2 * M_PI;
        ctx->wavefront[i] = amp * cos(phase) + I * (amp * sin(phase));
    }
}

void gs_cpu_step(GSContext *ctx, int step_idx) {
    int npixels = ctx->width * ctx->height;
    int current_image_idx = step_idx % ctx->num_images;

    // 1. Enforce intensity constraint
    double *target_intensity = ctx->images[current_image_idx];

    for (int i = 0; i < npixels; ++i) {
        double r = creal(ctx->wavefront[i]);
        double im = cimag(ctx->wavefront[i]);
        double current_amp_sq = r*r + im*im;
        double current_amp = sqrt(current_amp_sq);
        double target_amp = sqrt(target_intensity[i]);

        if (current_amp > 1e-9) {
            double scale = target_amp / current_amp;
            ctx->wavefront[i] *= scale;
        } else {
             ctx->wavefront[i] = target_amp;
        }
    }

    // 2. Propagate to next plane
    if (step_idx % 2 == 0) {
        fftw_execute(ctx->forward_plan);
    } else {
        fftw_execute(ctx->backward_plan);
        // Normalize after backward transform
        double scale = 1.0 / npixels;
        for(int i=0; i<npixels; ++i) {
             ctx->wavefront[i] *= scale;
        }
    }
}

void gs_cpu_cleanup(GSContext *ctx) {
    if (ctx->wavefront) fftw_free(ctx->wavefront);
    if (ctx->forward_plan) fftw_destroy_plan(ctx->forward_plan);
    if (ctx->backward_plan) fftw_destroy_plan(ctx->backward_plan);
}

void gs_cpu_get_result(GSContext *ctx, fftw_complex *output) {
    if (!ctx->wavefront || !output) return;
    memcpy(output, ctx->wavefront, sizeof(fftw_complex) * ctx->width * ctx->height);
}
