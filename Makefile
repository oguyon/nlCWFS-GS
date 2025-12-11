# Makefile for Gerchberg-Saxton Algorithm

# Compiler settings
CC = gcc
CFLAGS = -Wall -O3
LDFLAGS = -lfftw3 -lm

# Check for nvcc
NVCC := $(shell which nvcc 2>/dev/null)
GPU_FLAGS =

# Output binary
TARGET = gs_solver

# Source files
SRCS = main.c gs_cpu.c
OBJS = $(SRCS:.c=.o)

# If nvcc is found, enable GPU support
ifneq ($(NVCC),)
    # Check if we should actually try to compile CUDA
    # For this environment, let's assume if nvcc is present we want it.
    # But since I know I am in an environment where I installed fftw but maybe not cuda,
    # I should be careful. The prompt says "If a GPU is present and libraries installed".
    # Since I cannot detect the GPU hardware easily in makefile without running code,
    # I'll rely on nvcc presence.

    CFLAGS += -DUSE_GPU -I/usr/local/cuda/include

    # CUDA source
    CU_SRCS = gs_gpu.cu
    CU_OBJS = $(CU_SRCS:.cu=.o)

    # CUDA flags
    NVCC_FLAGS = -O3 -c
    LDFLAGS += -L/usr/local/cuda/lib64 -lcudart -lcufft -lstdc++

    all: $(TARGET)

    $(TARGET): $(OBJS) $(CU_OBJS)
		$(CC) -o $@ $^ $(LDFLAGS)

    %.o: %.c
		$(CC) $(CFLAGS) -c $< -o $@

    %.o: %.cu
		$(NVCC) $(NVCC_FLAGS) $< -o $@

else
    all: $(TARGET)

    $(TARGET): $(OBJS)
		$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

    %.o: %.c
		$(CC) $(CFLAGS) -c $< -o $@

endif

clean:
	rm -f $(TARGET) *.o

.PHONY: all clean
