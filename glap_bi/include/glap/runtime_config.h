#pragma once

#include <stddef.h>

namespace GLAP
{
    struct RuntimeConfig
    {
        // ---- CPU Parallel Execution Parameters ----
        bool cpu_parallel = false;
        bool dynamic_threads = false;
        int num_threads = 16;

        bool range_view = false;

        // ---- GPU Streaming Parameters ----
        bool gpu_streams = false;
        int num_streams = 4;                // Number of CUDA streams for GPU pipeline
        size_t stream_chunk_size = 1 << 20; // Chunk size (in elements) per stream (default: 1M)
        bool pool_optimization = false;     // Enable custom memory pool management

        // ---- Parallel Processing Thresholds ----
        // Minimum sizes for which parallel processing is used
        // 0 means no parallel processing is used
        size_t threshold_projection = 0;   // For projection operations
        size_t threshold_filter = 0;       // For filter operations
        size_t threshold_groupby = 1000;   // For group-by operations
        size_t threshold_aggregate = 500;  // For aggregate operations
        size_t threshold_topk = 0;         // For sorting/top-k operations
        size_t threshold_traversal = 1000; // For graph traversal operations
        size_t parallel_chunk_size = 64;   // Default chunk size for scheduling

        // GPU Device to Host Copy Speed (in bytes/ms)
        size_t copy_speed = 6000000;

        // ---- Traversal Placement Rule Parameters ----
        size_t block_size = 256;
        size_t sm_count = 82;
        double traversal_r_case1_gpu = 100.0;
        double traversal_r_case1_cpu = 40.0;
        double traversal_alpha = 100.0;
    };
} // namespace GLAP
