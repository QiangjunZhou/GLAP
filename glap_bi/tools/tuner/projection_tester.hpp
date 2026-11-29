#pragma once
#include "parallel_tuner.hpp"
#include <fstream>

// Test structure to represent an indexed item
struct IndexedItem
{
    int value;

    IndexedItem() : value(0) {}
    IndexedItem(int v) : value(v) {}
};

// Test implementation for the ProjectionWithIndex operation
class ProjectionWithIndexTester : public OperationTester
{
private:
    Operation op_type;
    // Pre-generate values for consistent results
    std::vector<int> values;

public:
    ProjectionWithIndexTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          op_type(Operation::ProjectionWithIndex)
    {
        // Pre-generate max possible values needed
        size_t max_size = 0;
        for (auto size : cfg.input_sizes)
        {
            max_size = std::max(max_size, size);
        }

        // Initialize with sequential values for predictable results
        values.resize(max_size);
        for (size_t i = 0; i < max_size; i++)
        {
            values[i] = static_cast<int>(i) + 1;
        }
    }

    void runAll() override
    {
        std::cout << "Running ProjectionWithIndex tests..." << std::endl;

        for (size_t size : input_sizes)
        {
            for (int threads : thread_counts)
            {
                for (size_t threshold : thresholds)
                {
                    // Skip if threshold >= size
                    if (threshold >= size)
                        continue;

                    TuningResult result = runTest(size, threads, threshold);
                    results.push_back(result);

                    // // Print progress
                    // std::cout << "ProjectionWithIndex: size=" << size
                    //           << ", threads=" << threads
                    //           << ", threshold=" << threshold
                    //           << ", speedup=" << result.speedup()
                    //           << ", correct=" << (result.correct ? "yes" : "no")
                    //           << std::endl;
                }
            }
        }
    }

    TuningResult runTest(size_t input_size, int num_threads, size_t threshold) override
    {
        TuningResult result;
        result.operation = op_type;
        result.input_size = input_size;
        result.num_threads = num_threads;
        result.threshold = threshold;
        result.correct = true;

        // Set up selector function similar to constructor pattern
        std::function<IndexedItem(uint32_t)> selector = [values = this->values](uint32_t idx)
        {
            return IndexedItem(values[idx]);
        };

        // Define result variables upfront
        std::vector<IndexedItem> seq_items, par_items;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_projection;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = measureAverageTime([&]()
                                             { seq_items = GLAP::CPU::Projection<IndexedItem>(input_size, selector); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_projection = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = measureAverageTime([&]()
                                             { par_items = GLAP::CPU::Projection<IndexedItem>(input_size, selector); });

        // ----- VALIDATION -----

        // Verify correctness after performance measurement
        if (validate)
        {
            std::vector<int> seq_result;
            std::vector<int> par_result;

            // Extract values for easier comparison
            seq_result.resize(seq_items.size());
            for (size_t i = 0; i < seq_items.size(); i++)
            {
                seq_result[i] = seq_items[i].value;
            }

            // Extract values for easier comparison
            par_result.resize(par_items.size());
            for (size_t i = 0; i < par_items.size(); i++)
            {
                par_result[i] = par_items[i].value;
            }

            // Compare results as sets instead of ordered sequences
            bool correct = true;
            if (seq_result.size() != par_result.size())
            {
                correct = false;
            }
            else
            {
                // Sort both vectors to compare as sets
                std::vector<int> sorted_seq = seq_result;
                std::vector<int> sorted_par = par_result;
                std::sort(sorted_seq.begin(), sorted_seq.end());
                std::sort(sorted_par.begin(), sorted_par.end());
                correct = (sorted_seq == sorted_par);
            }

            // Check if results match
            result.correct = correct;

            // If results don't match, save them to files for debugging
            if (!result.correct)
            {
                saveMismatchedResults("ProjectionWithIndex", input_size, num_threads, threshold,
                                      seq_result, par_result, &values);
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_projection = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(values.data(), input_size * sizeof(int));
            result.gpu_copy_size = input_size * sizeof(int);
        }
        else
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_size = 0;
        }

        return result;
    }
};
