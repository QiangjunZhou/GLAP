#pragma once

#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <device_atomic_functions.h>

// ceil(x/y)
#define CEIL(x, y) ((x + y - 1) / y)
#define WARP_SIZE 32
#define MAX_BLOCK_THREADS 1024
#define MAX_GRID_X_SIZE ((1ULL << 31) - 1)
#define MAX_GRID_Y_Z_SIZE 65535

typedef unsigned long long int uint64_cu;

// Check CUDA error and print error message
void checkCudaError(const char *message)
{
    cudaError_t cudaError = cudaGetLastError();
    if (cudaError != cudaSuccess)
    {
        fprintf(stderr, "CUDA error (in %s): %s\n", message, cudaGetErrorString(cudaError));
        exit(EXIT_FAILURE);
    }
}

// Convenience function for checking CUDA runtime API results
// can be wrapped around any runtime API call. No-op in release builds.
inline cudaError_t checkCuda(cudaError_t result)
{
#if defined(DEBUG) || defined(_DEBUG)
    if (result != cudaSuccess)
    {
        fprintf(stderr, "CUDA Runtime Error: %s\n", cudaGetErrorString(result));
        assert(result == cudaSuccess);
    }
#endif
    return result;
}

// Get the free memory on the device
inline size_t getFreeGPUMemory()
{
    size_t free_bytes = 0, total_bytes = 0;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    checkCudaError("cudaMemGetInfo");
    return free_bytes;
}

// Print the free memory on the device
inline void printFreeGPUMemory()
{
    size_t free_bytes = getFreeGPUMemory();
    printf("Free GPU memory: %lu bytes, %lu MB, %lu GB\n", free_bytes, free_bytes / (1024 * 1024), free_bytes / (1024 * 1024 * 1024));
}

// check if the grid and block dimensions are within the maximum allowed size
inline void checkCudaDims(const dim3 &grid, const dim3 &block)
{
    if (grid.x == 0 || grid.y == 0 || grid.z == 0)
    {
        printf("Error: Grid dimensions must be greater than 0.\n");
        exit(EXIT_FAILURE);
    }

    if (block.x == 0 || block.y == 0 || block.z == 0)
    {
        printf("Error: Block dimensions must be greater than 0.\n");
        exit(EXIT_FAILURE);
    }

    if (grid.x > MAX_GRID_X_SIZE || grid.y > MAX_GRID_Y_Z_SIZE || grid.z > MAX_GRID_Y_Z_SIZE)
    {
        printf("Error: Grid dimensions exceed the maximum allowed size of (%llu, %d, %d).\n",
               MAX_GRID_X_SIZE, MAX_GRID_Y_Z_SIZE, MAX_GRID_Y_Z_SIZE);
        printf("Input grid dimensions: (%d, %d, %d).\n", grid.x, grid.y, grid.z);
        exit(EXIT_FAILURE);
    }

    if (block.x * block.y * block.z > MAX_BLOCK_THREADS)
    {
        printf("Error: Block dimensions exceed the maximum number of threads per block of (%d).\n", MAX_BLOCK_THREADS);
        exit(EXIT_FAILURE);
    }
}

__device__ uint64_t atomicAddUint64(uint64_t *address, uint64_t val)
{
    uint64_cu *address_as_ull = (uint64_cu *)address;
    uint64_cu old = *address_as_ull, assumed;

    do
    {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, static_cast<uint64_cu>(assumed + val));
    } while (assumed != old);

    return static_cast<uint64_t>(old);
}

// Helper function for atomic addition in kernel (uint32_t version)
__device__ inline uint32_t atomicAddWrapper(uint32_t *address, uint32_t val)
{
    return atomicAdd(address, val);
}

// Helper function for atomic addition in kernel (uint64_t version)
__device__ inline uint64_t atomicAddWrapper(uint64_t *address, uint32_t val)
{
    return atomicAddUint64(address, val);
}
#endif // __CUDACC__

// Common functions for both CPU and GPU
#ifdef __CUDACC__
__host__ __device__
#endif
    bool isLeapYear(uint32_t year)
{
    return ((year % 4 == 0 && year % 100 != 0) || (year % 400 == 0));
}

#ifdef __CUDACC__
__host__ __device__
#endif
    uint32_t extractYear(int64_t timestamp)
{
    // Timestamp is in milliseconds since 1970-01-01 00:00:00 UTC
    // Convert to seconds
    int64_t seconds = timestamp / 1000;

    // Unix epoch for January 1, 1970
    const int64_t epoch_start_year = 1970;
    const int64_t seconds_per_year = 31536000; // 365 days * 24 * 60 * 60

    // Determine the leap years to correct the year count
    const int64_t leap_seconds_per_year = 31622400; // 366 days for leap year

    int64_t current_year = epoch_start_year;
    while (true)
    {
        int64_t year_seconds = (isLeapYear(current_year)) ? leap_seconds_per_year : seconds_per_year;

        if (seconds < year_seconds)
            break;

        seconds -= year_seconds;
        current_year += 1;
    }

    return current_year;
}
