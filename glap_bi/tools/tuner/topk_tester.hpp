#pragma once
#include <vector>
#include <string>
#include <functional>
#include "parallel_tuner.hpp"

// Simple test item for TopK operation with two keys for sorting
struct TopKItem
{
    int k1; // Primary sort key (descending)
    int k2; // Secondary sort key (ascending)
    int value;

    TopKItem() : k1(0), k2(0), value(0) {}
    TopKItem(int key1, int key2, int val) : k1(key1), k2(key2), value(val) {}

    // Define the sort order similar to Result in bi1.hpp
    // k1 descending, k2 ascending
    bool operator<(const TopKItem &other) const
    {
        if (k1 != other.k1)
            return k1 > other.k1;
        else
            return k2 < other.k2;
    }

    // operator<<
    friend std::ostream &operator<<(std::ostream &os, const TopKItem &item)
    {
        os << "(" << item.k1 << ", " << item.k2 << ", " << item.value << ")";
        return os;
    }
};

// Test implementation for the TopK operation
class TopKTester : public OperationTester
{
private:
    Operation op_type;
    // Data generator for consistent results
    IntVectorGenerator data_generator;
    // Pre-generated test items
    std::vector<TopKItem> items;

public:
    TopKTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          op_type(Operation::TopK),
          data_generator(1, 1000) // Use values in range [1, 1000]
    {
        // Set fixed seed for reproducibility
        data_generator.setSeed(42);

        // Pre-generate max possible values needed
        size_t max_size = 0;
        for (auto size : cfg.input_sizes)
        {
            max_size = std::max(max_size, size);
        }

        // Need at least one test size
        if (max_size == 0)
        {
            max_size = 1;
        }

        // Generate random values for test items
        std::vector<int> values = data_generator.generate(max_size * 2); // Generate twice as many values

        // Initialize test items with semi-random data
        items.reserve(max_size);

        // Use fixed RNG for reproducibility of flags and other attributes
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> k1_dist(1, 100); // Primary key range

        for (size_t i = 0; i < max_size; i++)
        {
            // Assign primary key (k1) - similar to year in Result, descending order
            int k1 = k1_dist(rng);

            // Assign secondary key (k2) - similar to lengthCategory in Result, ascending order
            int k2 = i % 5; // 5 different categories, like lengthCategory

            // Assign value from generated values
            int value = values[i];

            items.push_back(TopKItem(k1, k2, value));
        }
    }

    void runAll() override
    {
        std::cout << "Running TopK tests..." << std::endl;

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

        // Create a subset of items for this test
        std::vector<TopKItem> test_items(items.begin(), items.begin() + input_size);

        // Choose k for TopK
        size_t k = 100;

        // Define result variables upfront
        std::vector<TopKItem> seq_result, par_result;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_topk;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = OperationTester::measureAverageTime([&]()
                                                              { seq_result = GLAP::CPU::TopK(test_items, k); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_topk = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = OperationTester::measureAverageTime([&]()
                                                              { par_result = GLAP::CPU::TopK(test_items, k); });

        // ----- VALIDATION -----

        // Verify correctness after performance measurement
        if (validate)
        {
            // Compare results - both results should have the same size
            bool correct = (seq_result.size() == par_result.size());

            // For TopK operations, the items should be identical and in the same order
            if (correct)
            {
                for (size_t i = 0; i < seq_result.size(); ++i)
                {
                    if (seq_result[i].k1 != par_result[i].k1 ||
                        seq_result[i].k2 != par_result[i].k2 ||
                        seq_result[i].value != par_result[i].value)
                    {
                        correct = false;
                        break;
                    }
                }
            }

            result.correct = correct;

            // If results don't match, save debug info
            if (!result.correct)
            {
                saveMismatchedResults("TopK", input_size, num_threads, threshold,
                                      seq_result, par_result);
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_topk = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(test_items.data(), test_items.size() * sizeof(TopKItem));
            result.gpu_copy_size = test_items.size() * sizeof(TopKItem);
        }
        else
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_size = 0;
        }

        return result;
    }
};
