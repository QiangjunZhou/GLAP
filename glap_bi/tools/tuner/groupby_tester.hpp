#pragma once
#include <vector>
#include <string>
#include <functional>
#include "parallel_tuner.hpp"

// MessageGroupKey-like test structure for the GroupBy operation
struct TestGroupKey
{
    int year;
    bool flag;
    int category;

    TestGroupKey() : year(0), flag(false), category(0) {}
    TestGroupKey(int y, bool f, int c) : year(y), flag(f), category(c) {}

    bool operator==(const TestGroupKey &other) const
    {
        return year == other.year && flag == other.flag && category == other.category;
    }

    struct hash
    {
        size_t operator()(const TestGroupKey &k) const
        {
            // Simple hash function combining the three fields
            return std::hash<int>()(k.year) ^
                   std::hash<bool>()(k.flag) ^
                   std::hash<int>()(k.category);
        }
    };
};

// Test message structure for GroupBy operation
struct TestMessage
{
    int id;
    int year;
    bool isFlag;
    int length;

    TestMessage() : id(0), year(0), isFlag(false), length(0) {}
    TestMessage(int i, int y, bool f, int l) : id(i), year(y), isFlag(f), length(l) {}
};

// Helper function to get a length category similar to the one used in bi1.hpp
inline int getTestLengthCategory(int length)
{
    if (length < 50)
        return 0; // short
    else if (length < 200)
        return 1; // medium
    else
        return 2; // long
}

// Test implementation for the GroupBy operation
class GroupByTester : public OperationTester
{
private:
    Operation op_type;
    // Data generator for consistent results
    IntVectorGenerator value_generator;
    // Pre-generate messages for consistent results
    std::vector<TestMessage> messages;

public:
    GroupByTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          op_type(Operation::GroupBy),
          value_generator(1, 1000) // Use values in range [1, 1000]
    {
        // Pre-generate max possible values needed
        size_t max_size = 0;
        for (auto size : cfg.input_sizes)
        {
            max_size = std::max(max_size, size);
        }

        // Initialize with semi-random data for realistic grouping
        messages.resize(max_size);

        // Use generator with fixed seed for reproducibility
        std::mt19937 rng(42);
        std::bernoulli_distribution flag_dist(0.3); // 30% chance of being true

        // Generate base values using our generator
        std::vector<int> base_values = value_generator.generate(max_size);

        for (size_t i = 0; i < max_size; i++)
        {
            // Use generated values for year and length
            int year = 2000 + (base_values[i] % 24);  // Years 2000-2023
            int length = 10 + (base_values[i] % 491); // Lengths 10-500

            messages[i] = TestMessage(
                static_cast<int>(i),
                year,
                flag_dist(rng),
                length);
        }
    }

    void runAll() override
    {
        std::cout << "Running GroupBy tests..." << std::endl;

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

        // Create a subset of messages for this test
        std::vector<TestMessage> input_messages(messages.begin(), messages.begin() + input_size);

        // Set up key selector function similar to the one in bi1.hpp
        auto keySelector = [](const TestMessage &m) -> TestGroupKey
        {
            return {
                m.year,
                m.isFlag,
                getTestLengthCategory(m.length)};
        };

        // Define result variables upfront
        std::unordered_map<TestGroupKey, std::vector<TestMessage>, TestGroupKey::hash> seq_result, par_result;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_groupby;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = measureAverageTime([&]()
                                             { seq_result = GLAP::CPU::GroupBy<TestGroupKey, TestMessage>(input_messages, keySelector); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_groupby = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = measureAverageTime([&]()
                                             { par_result = GLAP::CPU::GroupBy<TestGroupKey, TestMessage>(input_messages, keySelector); });

        // ----- VALIDATION -----

        // Verify correctness after performance measurement
        if (validate)
        {
            // Compare results
            bool correct = true;

            if (seq_result.size() != par_result.size())
            {
                correct = false;
            }
            else
            {
                // Check each group
                for (const auto &seq_pair : seq_result)
                {
                    const TestGroupKey &key = seq_pair.first;
                    const std::vector<TestMessage> &seq_messages = seq_pair.second;

                    // Find corresponding group in parallel result
                    auto par_it = par_result.find(key);
                    if (par_it == par_result.end())
                    {
                        correct = false;
                        break;
                    }

                    const std::vector<TestMessage> &par_messages = par_it->second;

                    // Check if group sizes match
                    if (seq_messages.size() != par_messages.size())
                    {
                        correct = false;
                        break;
                    }

                    // Check if group contents match (as sets, not sequences)
                    std::vector<int> seq_ids, par_ids;
                    seq_ids.reserve(seq_messages.size());
                    par_ids.reserve(par_messages.size());

                    for (const auto &msg : seq_messages)
                        seq_ids.push_back(msg.id);
                    for (const auto &msg : par_messages)
                        par_ids.push_back(msg.id);

                    std::sort(seq_ids.begin(), seq_ids.end());
                    std::sort(par_ids.begin(), par_ids.end());

                    if (seq_ids != par_ids)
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
                // Convert group results to vectors for saving
                std::vector<int> seq_group_sizes, par_group_sizes;

                for (const auto &group : seq_result)
                {
                    seq_group_sizes.push_back(group.second.size());
                }

                for (const auto &group : par_result)
                {
                    par_group_sizes.push_back(group.second.size());
                }

                // Save for debugging
                saveMismatchedResults("GroupBy", input_size, num_threads, threshold,
                                      seq_group_sizes, par_group_sizes);
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_groupby = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(input_messages.data(), input_size * sizeof(TestMessage));
            result.gpu_copy_size = input_size * sizeof(TestMessage);
        }
        else
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_size = 0;
        }

        return result;
    }
};

// Test implementation for the GroupByCustomHash operation
class GroupByCustomHashTester : public OperationTester
{
private:
    Operation op_type;
    // Use data generator for consistent results
    IntVectorGenerator data_generator;

public:
    GroupByCustomHashTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          op_type(Operation::GroupByCustomHash),
          data_generator(1, 1000) // Use values in range [1, 1000]
    {
        // Set fixed seed for reproducibility
        data_generator.setSeed(42);
    }

    void runAll() override
    {
        std::cout << "Running GroupByCustomHash tests..." << std::endl;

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

        // Generate test data
        std::vector<int> input_values = data_generator.generate(input_size);

        // Set up a simple key selector function that groups by value % 10
        auto keySelector = [](const int &value) -> int
        {
            return value % 10;
        };

        // Define our custom hash for int
        struct IntHash
        {
            size_t operator()(const int &k) const
            {
                return std::hash<int>()(k);
            }
        };

        // Define result variables upfront
        std::unordered_map<int, std::vector<int>, IntHash> seq_result, par_result;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_groupby;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = measureAverageTime([&]()
                                             { seq_result = GLAP::CPU::GroupBy<int, int, IntHash>(input_values, keySelector); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_groupby = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = measureAverageTime([&]()
                                             { par_result = GLAP::CPU::GroupBy<int, int, IntHash>(input_values, keySelector); });

        // ----- VALIDATION -----

        // Verify correctness after performance measurement
        if (validate)
        {
            // Compare results
            bool correct = true;

            if (seq_result.size() != par_result.size())
            {
                correct = false;
            }
            else
            {
                // Check each group
                for (const auto &seq_pair : seq_result)
                {
                    const int &key = seq_pair.first;
                    const std::vector<int> &seq_values = seq_pair.second;

                    // Find corresponding group in parallel result
                    auto par_it = par_result.find(key);
                    if (par_it == par_result.end())
                    {
                        correct = false;
                        break;
                    }

                    const std::vector<int> &par_values = par_it->second;

                    // Check if group sizes match
                    if (seq_values.size() != par_values.size())
                    {
                        correct = false;
                        break;
                    }

                    // Check if group contents match (as sets, not sequences)
                    std::vector<int> sorted_seq = seq_values;
                    std::vector<int> sorted_par = par_values;

                    std::sort(sorted_seq.begin(), sorted_seq.end());
                    std::sort(sorted_par.begin(), sorted_par.end());

                    if (sorted_seq != sorted_par)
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
                // Convert group results to vectors for saving
                std::vector<int> seq_group_sizes, par_group_sizes;

                for (const auto &group : seq_result)
                {
                    seq_group_sizes.push_back(group.second.size());
                }

                for (const auto &group : par_result)
                {
                    par_group_sizes.push_back(group.second.size());
                }

                // Save for debugging
                saveMismatchedResults("GroupByCustomHash", input_size, num_threads, threshold,
                                      seq_group_sizes, par_group_sizes, &input_values);
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_groupby = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(input_values.data(), input_size * sizeof(int));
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
