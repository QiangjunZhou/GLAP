#pragma once
#include <vector>
#include <string>
#include <functional>
#include "parallel_tuner.hpp"

// Test structure for aggregation
struct AggregateItem
{
    int id;
    int value;
    bool flag;

    AggregateItem() : id(0), value(0), flag(false) {}
    AggregateItem(int i, int v, bool f) : id(i), value(v), flag(f) {}
};

// Simple stats structure similar to MessageStats
struct TestStats
{
    int count;
    int sum;

    TestStats() : count(0), sum(0) {}

    void addItem(int value)
    {
        count++;
        sum += value;
    }

    double getAverage() const
    {
        return count > 0 ? static_cast<double>(sum) / count : 0.0;
    }

    double getPercentage(int total) const
    {
        return total > 0 ? static_cast<double>(count) * 100 / total : 0.0;
    }
};

// Result structure for aggregation
struct AggregateResult
{
    int key;
    bool flag;
    int count;
    double average;
    int sum;
    double percentage;

    AggregateResult() : key(0), flag(false), count(0), average(0), sum(0), percentage(0) {}
    AggregateResult(int k, bool f, int c, double a, int s, double p)
        : key(k), flag(f), count(c), average(a), sum(s), percentage(p) {}

    bool operator==(const AggregateResult &other) const
    {
        // Allow small floating point differences
        const double epsilon = 0.0001;
        return key == other.key &&
               flag == other.flag &&
               count == other.count &&
               std::abs(average - other.average) < epsilon &&
               sum == other.sum &&
               std::abs(percentage - other.percentage) < epsilon;
    }
};

// Tester for AggregateCount operations
class AggregateCountTester : public OperationTester
{
private:
    Operation op_type;
    // Use data generator for consistent results
    IntVectorGenerator data_generator;
    // Pre-generate items for consistent results
    std::vector<AggregateItem> items;
    // Filter rate (percentage of items that should pass the filter)
    double filter_rate;

public:
    AggregateCountTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          op_type(Operation::AggregateCount),
          data_generator(1, 1000), // Use values in range [1, 1000]
          filter_rate(0.3)         // Default filter rate: 30%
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

        // Initialize with semi-random data
        items.resize(max_size);

        // Generate base values using our generator
        std::vector<int> base_values = data_generator.generate(max_size);

        // Use a fixed seed RNG for flag generation
        std::mt19937 rng(42);
        std::bernoulli_distribution flag_dist(0.3); // 30% chance of being true

        for (size_t i = 0; i < max_size; i++)
        {
            items[i] = AggregateItem(
                static_cast<int>(i),
                base_values[i],
                flag_dist(rng));
        }
    }

    void runAll() override
    {
        std::cout << "Running AggregateCount tests..." << std::endl;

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
        std::vector<AggregateItem> test_items(items.begin(), items.begin() + input_size);

        // Calculate threshold value based on filter_rate
        // First find the value distribution
        std::vector<int> values;
        values.reserve(test_items.size());
        for (const auto &item : test_items)
        {
            values.push_back(item.value);
        }

        // Sort values to find the percentile corresponding to filter_rate
        std::sort(values.begin(), values.end());

        // Calculate index at the desired percentile
        size_t percentile_idx = static_cast<size_t>(values.size() * filter_rate);
        if (percentile_idx >= values.size())
        {
            percentile_idx = values.size() - 1;
        }

        // Set threshold_value to the value at the desired percentile
        int threshold_value = values[percentile_idx];

        // Set up predicate function to filter items below the threshold
        auto predicate = [threshold_value](const AggregateItem &item)
        {
            return item.value < threshold_value;
        };

        // Define result variables upfront
        uint64_t seq_count = 0, par_count = 0;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_aggregate;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = measureAverageTime([&]()
                                             { seq_count = GLAP::CPU::Aggregate<AggregateItem, decltype(predicate), uint64_t>(test_items, predicate); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_aggregate = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = measureAverageTime([&]()
                                             { par_count = GLAP::CPU::Aggregate<AggregateItem, decltype(predicate), uint64_t>(test_items, predicate); });

        // ----- VALIDATION -----

        // Verify correctness after performance measurement
        if (validate)
        {
            // Compare results
            result.correct = (seq_count == par_count);

            // If results don't match, save debug info
            if (!result.correct)
            {
                // Convert to vector of int to match saveMismatchedResults requirements
                std::vector<int> seq_result = {static_cast<int>(seq_count)};
                std::vector<int> par_result = {static_cast<int>(par_count)};

                // Pass vectors of the same type for all parameters
                OperationTester::saveMismatchedResults("AggregateCount", input_size, num_threads, threshold,
                                                       seq_result, par_result);

                // // Print details about the mismatch
                // std::cout << "Validation failed! Sequential count: " << seq_count
                //           << ", Parallel count: " << par_count << std::endl;
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_aggregate = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(values.data(), values.size() * sizeof(int));
            result.gpu_copy_size = values.size() * sizeof(int);
        }
        else
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_size = 0;
        }

        return result;
    }

    // Set the filter rate (what percentage of items should pass the filter)
    void setFilterRate(double rate)
    {
        // Ensure rate is between 0 and 1
        filter_rate = std::max(0.0, std::min(1.0, rate));
    }
};

// Key structure for AggregateVector test
struct AggregateKey
{
    int key;
    bool flag;

    AggregateKey() : key(0), flag(false) {}
    AggregateKey(int k, bool f) : key(k), flag(f) {}

    bool operator==(const AggregateKey &other) const
    {
        return key == other.key && flag == other.flag;
    }

    struct hash
    {
        size_t operator()(const AggregateKey &k) const
        {
            return std::hash<int>()(k.key) ^ std::hash<bool>()(k.flag);
        }
    };
};

// Helper function to create AggregateItems from integer values
inline std::vector<AggregateItem> createAggregateItems(const std::vector<int> &values, std::mt19937 &rng)
{
    std::vector<AggregateItem> items;
    items.reserve(values.size());

    std::bernoulli_distribution flag_dist(0.3); // 30% chance of being true

    for (size_t i = 0; i < values.size(); i++)
    {
        items.push_back(AggregateItem(
            static_cast<int>(i),
            values[i],
            flag_dist(rng)));
    }

    return items;
}

// Tester for AggregateVector operations
class AggregateVectorTester : public OperationTester
{
private:
    Operation op_type;
    // Data generator for consistent results
    IntVectorGenerator data_generator;
    // Pre-generate grouped data for consistent results
    std::unordered_map<AggregateKey, std::vector<AggregateItem>, AggregateKey::hash> grouped_data;
    int totalCount;

public:
    AggregateVectorTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          op_type(Operation::AggregateVector),
          data_generator(1, 1000), // Use values in range [1, 1000]
          totalCount(0)
    {
        // Set fixed seed for reproducibility
        data_generator.setSeed(42);

        // Find maximum size needed for tests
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

        // Use fixed seed RNG for reproducibility
        std::mt19937 rng(42);

        // Generate a larger set of values for item creation
        std::vector<int> base_values = data_generator.generate(max_size * 10);

        // Create AggregateItems from the generated values
        std::vector<AggregateItem> all_items = createAggregateItems(base_values, rng);

        // Distribute items into groups
        totalCount = 0;
        for (size_t i = 0; i < max_size; i++)
        {
            // Create a guaranteed unique key
            AggregateKey key(static_cast<int>(i), i % 2 == 0);

            // Add 5-15 items to each group
            std::uniform_int_distribution<int> size_dist(5, 15);
            int group_size = size_dist(rng);

            auto &group = grouped_data[key];
            group.reserve(group_size);

            for (int j = 0; j < group_size; j++)
            {
                // Pick a random item from our pre-generated set
                std::uniform_int_distribution<size_t> item_idx_dist(0, all_items.size() - 1);
                size_t item_idx = item_idx_dist(rng);
                group.push_back(all_items[item_idx]);
                totalCount++;
            }
        }

        // Check if we have the correct number of groups
        if (grouped_data.size() != max_size)
        {
            std::cout << "Warning: Expected " << max_size << " groups but got "
                      << grouped_data.size() << ". Adding missing groups." << std::endl;

            // Add any missing groups to reach the required size
            for (size_t i = 0; i < max_size; i++)
            {
                AggregateKey key(static_cast<int>(i), i % 2 == 0);
                if (grouped_data.find(key) == grouped_data.end())
                {
                    // Add a small group with 1 item
                    auto &group = grouped_data[key];
                    group.push_back(all_items[0]); // Just use the first item
                    totalCount++;
                }
            }
        }
    }

    void runAll() override
    {
        std::cout << "Running AggregateVector tests..." << std::endl;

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

        // Create a subset of grouped data for this test
        // We'll take the first 'input_size' groups if possible
        std::unordered_map<AggregateKey, std::vector<AggregateItem>, AggregateKey::hash> test_groups;
        size_t count = 0;
        for (const auto &pair : grouped_data)
        {
            if (count >= input_size)
                break;
            test_groups[pair.first] = pair.second;
            count++;
        }

        // Set up aggregator function similar to aggr
        auto aggregator = [totalCount = this->totalCount](
                              const AggregateKey &key,
                              const std::vector<AggregateItem> &items) -> AggregateResult
        {
            TestStats stats;
            for (auto &item : items)
            {
                stats.addItem(item.value);
            }
            return AggregateResult{
                key.key,
                key.flag,
                stats.count,
                stats.getAverage(),
                stats.sum,
                stats.getPercentage(totalCount)};
        };

        // Define result variables upfront
        std::vector<AggregateResult> seq_result, par_result;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_aggregate;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = measureAverageTime([&]()
                                             { seq_result = GLAP::CPU::Aggregate(test_groups, aggregator); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_aggregate = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = measureAverageTime([&]()
                                             { par_result = GLAP::CPU::Aggregate(test_groups, aggregator); });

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
                // Convert to maps for easier comparison
                std::map<std::pair<int, bool>, AggregateResult> seq_map, par_map;

                for (const auto &r : seq_result)
                {
                    std::pair<int, bool> key(r.key, r.flag);
                    seq_map[key] = r;
                }

                for (const auto &r : par_result)
                {
                    std::pair<int, bool> key(r.key, r.flag);
                    par_map[key] = r;
                }

                // Compare each result
                for (const auto &pair : seq_map)
                {
                    auto par_it = par_map.find(pair.first);
                    if (par_it == par_map.end() || !(pair.second == par_it->second))
                    {
                        correct = false;
                        break;
                    }
                }
            }

            result.correct = correct;

            // If results don't match, save debugging information
            if (!result.correct)
            {
                // Convert results to simple vectors of counts for comparison
                std::vector<int> seq_counts, par_counts;

                for (const auto &r : seq_result)
                {
                    seq_counts.push_back(r.count);
                }

                for (const auto &r : par_result)
                {
                    par_counts.push_back(r.count);
                }

                OperationTester::saveMismatchedResults("AggregateVector", input_size, num_threads, threshold,
                                                       seq_counts, par_counts);
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_aggregate = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(seq_result.data(), seq_result.size() * sizeof(AggregateResult));
            result.gpu_copy_size = seq_result.size() * sizeof(AggregateResult);
        }
        else
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_size = 0;
        }

        return result;
    }
};

// Simple struct to represent a custom map with different key and value types
struct CustomMap
{
    typedef int key_type;
    typedef std::vector<float> mapped_type;

    std::unordered_map<key_type, mapped_type> data;

    size_t size() const { return data.size(); }

    auto begin() { return data.begin(); }
    auto end() { return data.end(); }
    auto begin() const { return data.begin(); }
    auto end() const { return data.end(); }

    mapped_type &operator[](const key_type &key) { return data[key]; }
    auto find(const key_type &key) { return data.find(key); }
};

// Tester for AggregateExplicit operations
class AggregateExplicitTester : public OperationTester
{
private:
    Operation op_type;
    // Data generator for consistent results
    FloatVectorGenerator data_generator;
    // Pre-generate custom map data for consistent results
    CustomMap grouped_data;
    int totalCount;

public:
    AggregateExplicitTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          op_type(Operation::AggregateExplicit),
          data_generator(0.0f, 100.0f), // Use values in range [0, 100]
          totalCount(0)
    {
        // Set fixed seed for reproducibility
        data_generator.setSeed(42);

        // Find maximum size needed for tests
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

        // Use fixed seed RNG for consistent group sizes
        std::mt19937 rng(42);

        // Ensure we create exactly max_size groups by using the index as the key
        for (size_t i = 1; i <= max_size; i++)
        {
            // Use i as the key to ensure uniqueness (avoid key 0)
            int key = static_cast<int>(i);

            // Generate 5-15 values for each key
            std::uniform_int_distribution<int> count_dist(5, 15);
            int value_count = count_dist(rng);

            // Generate values for this group
            auto values = data_generator.generate(value_count);

            // Add values to the vector for this key
            auto &group_values = grouped_data.data[key];
            group_values.insert(group_values.end(), values.begin(), values.end());
            totalCount += value_count;
        }

        // Check if we have the correct number of groups
        if (grouped_data.size() != max_size)
        {
            std::cout << "Warning: AggregateExplicitTester expected " << max_size << " groups but got "
                      << grouped_data.size() << ". Adding missing groups." << std::endl;

            // Add any missing groups
            for (size_t i = 1; i <= max_size; i++)
            {
                int key = static_cast<int>(i);
                if (grouped_data.data.find(key) == grouped_data.data.end())
                {
                    // Add a small group with 1 generated value
                    auto values = data_generator.generate(1);
                    grouped_data.data[key] = values;
                    totalCount++;
                }
            }
        }
    }

    void runAll() override
    {
        std::cout << "Running AggregateExplicit tests..." << std::endl;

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

        // Create a subset of grouped data for this test
        CustomMap test_groups;
        size_t count = 0;
        for (const auto &pair : grouped_data.data)
        {
            if (count >= input_size)
                break;
            test_groups.data[pair.first] = pair.second;
            count++;
        }

        // Set up aggregator function that calculates stats from float vectors
        // Use an explicit return type (AggregateResult) for the test
        std::function<AggregateResult(const int &, const std::vector<float> &)> aggregator =
            [totalCount = this->totalCount](const int &key, const std::vector<float> &values) -> AggregateResult
        {
            // Calculate stats for this group
            int count = values.size();
            double sum = 0.0;
            for (float value : values)
            {
                sum += value;
            }

            double avg = count > 0 ? sum / count : 0.0;
            double percentage = totalCount > 0 ? (count * 100.0) / totalCount : 0.0;

            // Return aggregate result with explicit type
            return AggregateResult{
                key,                   // key
                key % 2 == 0,          // flag (even/odd key)
                count,                 // count
                avg,                   // average
                static_cast<int>(sum), // sum (converted to int)
                percentage             // percentage
            };
        };

        // Define result variables upfront
        std::vector<AggregateResult> seq_result, par_result;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_aggregate;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = measureAverageTime([&]()
                                             { seq_result = GLAP::CPU::Aggregate<CustomMap, AggregateResult>(test_groups, aggregator); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_aggregate = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = measureAverageTime([&]()
                                             { par_result = GLAP::CPU::Aggregate<CustomMap, AggregateResult>(test_groups, aggregator); });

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
                // Create maps for comparison by key
                std::map<int, AggregateResult> seq_map, par_map;

                for (const auto &r : seq_result)
                {
                    seq_map[r.key] = r;
                }

                for (const auto &r : par_result)
                {
                    par_map[r.key] = r;
                }

                // Compare each result
                for (const auto &pair : seq_map)
                {
                    auto par_it = par_map.find(pair.first);
                    if (par_it == par_map.end() || !(pair.second == par_it->second))
                    {
                        correct = false;
                        break;
                    }
                }
            }

            result.correct = correct;

            // If results don't match, save debugging information
            if (!result.correct)
            {
                // Convert results to simple vectors of counts for comparison
                std::vector<int> seq_counts, par_counts;

                for (const auto &r : seq_result)
                {
                    seq_counts.push_back(r.count);
                }

                for (const auto &r : par_result)
                {
                    par_counts.push_back(r.count);
                }

                OperationTester::saveMismatchedResults("AggregateExplicit", input_size, num_threads, threshold,
                                                       seq_counts, par_counts);
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_aggregate = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(seq_result.data(), seq_result.size() * sizeof(AggregateResult));
            result.gpu_copy_size = seq_result.size() * sizeof(AggregateResult);
        }
        else
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_size = 0;
        }

        return result;
    }
};
