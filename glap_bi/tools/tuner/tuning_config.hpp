#pragma once
#include <vector>
#include <string>
#include <omp.h>
#define DEBUG_TUNING_CONFIG 0

// Extended configuration specifically for tuning operations
struct TuningConfig
{
    // Default thread counts to test
    std::vector<int> thread_counts = {2, 4, 8, 16};

    // Default thresholds to test
    // std::vector<size_t> thresholds = {100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000, 5000000};
    std::vector<size_t> thresholds = {100, 500, 1000, 5000, 10000, 50000, 100000, 500000};

    // Default input sizes to test
    // std::vector<size_t> input_sizes = {1000, 5000, 10000, 50000, 100000, 500000, 1000000, 5000000, 10000000};
    std::vector<size_t> input_sizes = {1000, 5000, 10000, 50000, 100000, 500000, 1000000};

    // Output directory for results
    std::string output_dir = "./tuning_results";

    // Number of repetitions for each test to get more accurate timing
    int repetitions = 3;

    // Whether to validate results against sequential execution
    bool validate_results = true;

    // Maximum execution time for a single test (in milliseconds)
    // Tests exceeding this will be terminated
    double max_test_time_ms = 10000.0; // 10 seconds

    // Whether to tune for GPU
    bool gpu_tuning = false;

    // GPU device ID
    int gpu_id = 0;

    // Constructor with default values
    TuningConfig()
    {
        // Adjust thread counts based on available hardware
        int max_threads = omp_get_max_threads();
        thread_counts.clear();

        // Add powers of 2 up to max_threads
        for (int i = 1; i <= max_threads; i *= 2)
        {
            thread_counts.push_back(i);
        }

        // Add max_threads if not already included
        if (thread_counts.back() != max_threads)
        {
            thread_counts.push_back(max_threads);
        }

        if (DEBUG_TUNING_CONFIG)
        {
            thread_counts = {1, 2, 4, 8};
            thresholds = {100};
            input_sizes = {1000};
            output_dir = "./debug_tuning_results";
            repetitions = 1;
            validate_results = true;
            max_test_time_ms = 1000.0;
        }
    }
};