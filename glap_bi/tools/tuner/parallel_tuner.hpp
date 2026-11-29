#pragma once
#include <vector>
#include <string>
#include <chrono>
#include <functional>
#include <unordered_map>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <random>
#include <utility>
#include <omp.h>
#include <filesystem>
#include "../../include/config.h"
#include "../../include/graph/types.h"
#include "../../include/graph/utils.h"
#include "../../include/graph/ops.cuh"
#include "tuning_config.hpp"

#ifndef DATAGENERATOR_H
#define DATAGENERATOR_H

// Interface for data generators
template <typename DataType>
class DataGenerator
{
public:
    virtual ~DataGenerator() = default;
    virtual DataType generate(size_t size) = 0;
};

// Random integer vector generator
class IntVectorGenerator : public DataGenerator<std::vector<int>>
{
private:
    int min_value;
    int max_value;
    std::mt19937 rng;

public:
    IntVectorGenerator(int min = 1, int max = 1e9)
        : min_value(min), max_value(max), rng(std::random_device{}()) {}

    // Set seed for reproducible generation
    void setSeed(unsigned int seed)
    {
        rng.seed(seed);
    }

    std::vector<int> generate(size_t size) override
    {
        std::vector<int> data(size);
        std::uniform_int_distribution<int> dist(min_value, max_value);

        for (size_t i = 0; i < size; ++i)
        {
            data[i] = dist(rng);
        }

        return data;
    }
};

// Float vector generator
class FloatVectorGenerator : public DataGenerator<std::vector<float>>
{
private:
    float min_value;
    float max_value;
    std::mt19937 rng;

public:
    FloatVectorGenerator(float min = 0.0f, float max = 1e9)
        : min_value(min), max_value(max), rng(std::random_device{}()) {}

    // Set seed for reproducible generation
    void setSeed(unsigned int seed)
    {
        rng.seed(seed);
    }

    std::vector<float> generate(size_t size) override
    {
        std::vector<float> data(size);
        std::uniform_real_distribution<float> dist(min_value, max_value);

        for (size_t i = 0; i < size; ++i)
        {
            data[i] = dist(rng);
        }

        return data;
    }
};

// Custom key class for testing GroupBy
class GroupKey
{
public:
    int key;

    GroupKey() : key(0) {}
    explicit GroupKey(int k) : key(k) {}

    bool operator==(const GroupKey &other) const
    {
        return key == other.key;
    }

    struct hash
    {
        size_t operator()(const GroupKey &k) const
        {
            return std::hash<int>()(k.key);
        }
    };
};

// Simple Edge structure for testing traversal
struct SimpleEdge
{
    int source;
    int target;
    int weight;

    SimpleEdge(int s, int t, int w) : source(s), target(t), weight(w) {}
};

// Simple RangeIndex structure for testing
struct SimpleRangeIndex
{
    std::vector<BI::VID> offset;
    std::vector<BI::VID> value;

    SimpleRangeIndex(size_t n_vertices, size_t avg_degree)
    {
        // Generate a random graph
        std::mt19937 rng{std::random_device{}()};
        std::uniform_int_distribution<int> degree_dist(1, avg_degree * 2);
        std::uniform_int_distribution<int> vertex_dist(0, n_vertices - 1);

        offset.resize(n_vertices + 1);
        offset[0] = 0;

        size_t total_edges = 0;
        for (size_t i = 0; i < n_vertices; ++i)
        {
            int degree = degree_dist(rng);
            total_edges += degree;
            offset[i + 1] = offset[i] + degree;
        }

        value.resize(total_edges);
        for (size_t i = 0; i < total_edges; ++i)
        {
            value[i] = vertex_dist(rng);
        }
    }
};

// CSR structure for storing edges
struct EdgeCSR
{
    std::vector<size_t> offset; // Offsets array, size = num_vertices + 1
    std::vector<int> value;     // Edges (neighbor IDs or tag IDs), size = num_edges
};

// Generator for random EdgeCSR graphs
class CSRGenerator
{
private:
    std::mt19937 rng;

public:
    CSRGenerator() : rng(std::random_device{}()) {}

    void setSeed(unsigned int seed)
    {
        rng.seed(seed);
    }

    // Generate a random EdgeCSR graph
    // num_vertices: number of vertices (CSR rows)
    // edges_per_vertex: number of edges per vertex (fixed, for simplicity)
    // value_max: the upper bound for edge destination (exclusive)
    EdgeCSR generate(size_t num_vertices, size_t edges_per_vertex, int value_max = 1e9)
    {
        EdgeCSR csr;
        size_t num_edges = num_vertices * edges_per_vertex;
        csr.offset.resize(num_vertices + 1);
        csr.value.resize(num_edges);

        std::uniform_int_distribution<int> value_dist(0, value_max - 1);

        // Fill offsets
        for (size_t i = 0; i <= num_vertices; ++i)
        {
            csr.offset[i] = i * edges_per_vertex;
        }

        // Fill values with random destinations/tags
        for (size_t i = 0; i < num_edges; ++i)
        {
            csr.value[i] = value_dist(rng);
        }

        return csr;
    }
};

#endif // DATAGENERATOR_H

// Define the operations to be tuned
enum class Operation
{
    Projection,
    ProjectionWithIndex,
    Filter,
    GroupBy,
    GroupByCustomHash,
    AggregateCount,
    AggregateVector,
    AggregateExplicit,
    AggregateMap,
    TopK,
    GetRangesFromIndex,
    Traversal,
    TraversalEdges
};

// Convert operation enum to string
inline std::string toString(Operation op)
{
    switch (op)
    {
    case Operation::Projection:
        return "Projection";
    case Operation::ProjectionWithIndex:
        return "ProjectionWithIndex";
    case Operation::Filter:
        return "Filter";
    case Operation::GroupBy:
        return "GroupBy";
    case Operation::GroupByCustomHash:
        return "GroupByCustomHash";
    case Operation::AggregateVector:
        return "AggregateVector";
    case Operation::AggregateExplicit:
        return "AggregateExplicit";
    case Operation::AggregateCount:
        return "AggregateCount";
    case Operation::AggregateMap:
        return "AggregateMap";
    case Operation::TopK:
        return "TopK";
    case Operation::GetRangesFromIndex:
        return "GetRangesFromIndex";
    case Operation::Traversal:
        return "Traversal";
    case Operation::TraversalEdges:
        return "TraversalEdges";
    default:
        return "Unknown";
    }
}

// Result of a tuning run
struct TuningResult
{
    Operation operation;  // Which operation was tested
    size_t input_size;    // Size of the input data
    int num_threads;      // Number of threads used
    size_t threshold;     // Threshold used
    double seq_time;      // Sequential execution time (ms)
    double par_time;      // Parallel execution time (ms)
    bool correct;         // Whether the result is correct
    double gpu_copy_time; // Time spent copying data to GPU (ms)
    size_t gpu_copy_size; // Size of data copied to GPU

    // Compute speedup
    double speedup() const
    {
        return seq_time / par_time;
    }

    // Output as CSV row
    std::string toCSV() const
    {
        std::stringstream ss;
        ss << ::toString(operation) << ","
           << input_size << ","
           << num_threads << ","
           << threshold << ","
           << seq_time << ","
           << par_time << ","
           << speedup() << ","
           << (correct ? "true" : "false") << ","
           << gpu_copy_time << ","
           << gpu_copy_size;
        return ss.str();
    }

    // CSV header
    static std::string csvHeader()
    {
        return "Operation,InputSize,Threads,Threshold,SequentialTime,ParallelTime,Speedup,Correct,GpuCopyTime,GpuCopySize(bytes)";
    }
};

// Abstract base class for an operation tester
class OperationTester
{
protected:
    std::vector<size_t> input_sizes;
    std::vector<int> thread_counts;
    std::vector<size_t> thresholds;
    std::vector<TuningResult> results;
    std::string output_file;
    int repetitions;
    bool validate;
    double max_test_time;
    bool gpu_tuning;

public:
    OperationTester(
        const std::vector<size_t> &sizes,
        const std::vector<int> &threads,
        const std::vector<size_t> &thresh,
        const std::string &outfile,
        int repeats,
        bool validate_results,
        double max_time_ms,
        bool gpu_tuning = false)
        : input_sizes(sizes),
          thread_counts(threads),
          thresholds(thresh),
          output_file(outfile),
          repetitions(repeats),
          validate(validate_results),
          max_test_time(max_time_ms),
          gpu_tuning(gpu_tuning) {}

    virtual ~OperationTester() = default;

    // Run all tuning tests for this operation
    virtual void runAll() = 0;

    // Run a specific test configuration
    virtual TuningResult runTest(size_t input_size, int num_threads, size_t threshold) = 0;

    TuningResult runTestWithSelectivity(size_t input_size, int num_threads, size_t threshold, double selectivity);

    // Get optimal configuration based on results
    virtual std::pair<int, size_t> getOptimalConfig(size_t target_size = 0)
    {
        if (results.empty())
        {
            return {1, 1000}; // Default if no results
        }

        // Find the best result for each input size
        std::unordered_map<size_t, TuningResult> best_by_size;

        for (const auto &result : results)
        {
            if (!result.correct)
                continue;

            if (best_by_size.find(result.input_size) == best_by_size.end() ||
                result.speedup() > best_by_size[result.input_size].speedup())
            {
                best_by_size[result.input_size] = result;
            }
        }

        // If target size is specified, try to find that or the next larger size
        if (target_size > 0)
        {
            // Find the closest input size >= target_size
            size_t closest_size = std::numeric_limits<size_t>::max();
            for (const auto &pair : best_by_size)
            {
                if (pair.first >= target_size && pair.first < closest_size)
                {
                    closest_size = pair.first;
                }
            }

            // If found, return its optimal config
            if (closest_size != std::numeric_limits<size_t>::max())
            {
                return {
                    best_by_size[closest_size].num_threads,
                    best_by_size[closest_size].threshold};
            }

            // If not found (all sizes are smaller), use the largest available
            size_t largest_size = 0;
            for (const auto &pair : best_by_size)
            {
                if (pair.first > largest_size)
                {
                    largest_size = pair.first;
                }
            }

            if (largest_size > 0)
            {
                return {
                    best_by_size[largest_size].num_threads,
                    best_by_size[largest_size].threshold};
            }
        }

        // Find most common optimal thread count and threshold for larger inputs
        std::unordered_map<int, int> thread_counts;
        std::unordered_map<size_t, int> thresholds;

        size_t max_input_size = 0;
        for (const auto &pair : best_by_size)
        {
            if (pair.first > max_input_size)
            {
                max_input_size = pair.first;
            }
        }

        // Consider all input sizes for the final decision
        for (const auto &pair : best_by_size)
        {
            thread_counts[pair.second.num_threads]++;
            thresholds[pair.second.threshold]++;
        }

        // Find the most common
        int best_threads = 1;
        size_t best_threshold = 1000;
        int max_thread_count = 0;
        int max_threshold_count = 0;

        for (const auto &pair : thread_counts)
        {
            if (pair.second > max_thread_count)
            {
                max_thread_count = pair.second;
                best_threads = pair.first;
            }
        }

        for (const auto &pair : thresholds)
        {
            if (pair.second > max_threshold_count)
            {
                max_threshold_count = pair.second;
                best_threshold = pair.first;
            }
        }

        return {best_threads, best_threshold};
    }

    // Find the optimal GPU threshold from tuning results
    virtual size_t getGpuConfig() const
    {
        // Returns the minimum input size (threshold) where gpu_copy_time < cpu_time.
        size_t min_gpu_input = 0, min_gpu_copy_size = 0;

        for (const auto &result : results)
        {
            // Only consider valid and correct results
            if (!result.correct)
                continue;
            auto cpu_time = std::min(result.seq_time, result.par_time);
            // Check if GPU copy time is less than CPU execution time
            if (result.gpu_copy_time < cpu_time)
            {
                if (min_gpu_input == 0 || result.input_size < min_gpu_input)
                {
                    min_gpu_input = result.input_size;
                    min_gpu_copy_size = result.gpu_copy_size;
                }
            }
        }
        return min_gpu_copy_size;
    }

    // Save results to CSV file
    void saveResults()
    {
        // Create directory if it doesn't exist
        std::filesystem::path filepath(output_file);
        std::filesystem::create_directories(filepath.parent_path());

        std::ofstream outfile(output_file);
        if (!outfile.is_open())
        {
            std::cerr << "Error: Cannot open output file " << output_file << std::endl;
            return;
        }

        // Write header
        outfile << TuningResult::csvHeader() << std::endl;

        // Write data
        for (const auto &result : results)
        {
            outfile << result.toCSV() << std::endl;
        }

        outfile.close();
    }

    // Get all results
    const std::vector<TuningResult> &getResults() const
    {
        return results;
    }

    // Save mismatched results for debugging
    template <typename T>
    void saveMismatchedResults(const std::string &operation_name,
                               size_t input_size,
                               int num_threads,
                               size_t threshold,
                               const std::vector<T> &seq_result,
                               const std::vector<T> &par_result,
                               const std::vector<T> *input_data = nullptr)
    {
        // Create filename with operation and parameters
        std::string base_filename = output_file + ".debug/" +
                                    "size" + std::to_string(input_size) +
                                    "_threads" + std::to_string(num_threads) +
                                    "_threshold" + std::to_string(threshold);

        // Create directory if needed
        std::filesystem::create_directories(std::filesystem::path(base_filename).parent_path());

        // Save sequential result
        std::ofstream seq_file(base_filename + "_seq.txt");
        if (seq_file.is_open())
        {
            seq_file << "# Sequential " << operation_name << " result size: " << seq_result.size() << std::endl;
            for (size_t i = 0; i < seq_result.size() && i < 1000; ++i)
            {
                seq_file << i << ": " << seq_result[i] << std::endl;
            }
            if (seq_result.size() > 1000)
            {
                seq_file << "... (truncated, showing first 1000 elements only)" << std::endl;
            }
            seq_file.close();
        }

        // Save parallel result
        std::ofstream par_file(base_filename + "_par.txt");
        if (par_file.is_open())
        {
            par_file << "# Parallel " << operation_name << " result size: " << par_result.size() << std::endl;
            for (size_t i = 0; i < par_result.size() && i < 1000; ++i)
            {
                par_file << i << ": " << par_result[i] << std::endl;
            }
            if (par_result.size() > 1000)
            {
                par_file << "... (truncated, showing first 1000 elements only)" << std::endl;
            }
            par_file.close();
        }

        // Save input data if provided
        if (input_data != nullptr)
        {
            std::ofstream input_file(base_filename + "_input.txt");
            if (input_file.is_open())
            {
                input_file << "# Input data size: " << input_data->size() << std::endl;
                for (size_t i = 0; i < input_data->size() && i < 1000; ++i)
                {
                    input_file << i << ": " << (*input_data)[i] << std::endl;
                }
                if (input_data->size() > 1000)
                {
                    input_file << "... (truncated, showing first 1000 elements only)" << std::endl;
                }
                input_file.close();
            }
        }

        std::cout << "Debug files saved with prefix: " << base_filename << std::endl;
    }

protected:
    // Helper to measure execution time with timeout
    template <typename Func>
    double measureTime(Func &&func, double timeout_ms = 0.0)
    {
        if (timeout_ms <= 0.0)
        {
            timeout_ms = max_test_time;
        }

        auto start = std::chrono::high_resolution_clock::now();
        func();
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
        return duration / 1000.0; // Convert to milliseconds
    }

    // Helper to run a test multiple times and get average
    template <typename Func>
    double measureAverageTime(Func &&func, int repeats = 0, double timeout_ms = 0.0)
    {
        if (repeats <= 0)
        {
            repeats = repetitions;
        }

        if (timeout_ms <= 0.0)
        {
            timeout_ms = max_test_time;
        }

        double total_time = 0.0;
        for (int i = 0; i < repeats; ++i)
        {
            double time = measureTime(func, timeout_ms);
            total_time += time;

            // If this run already exceeds timeout, don't continue
            if (time >= timeout_ms)
            {
                return time; // Just return the timeout value
            }
        }
        return total_time / repeats;
    }

    // // Helper function to measure cudaMemcpy time (in milliseconds)
    // double measureCudaMemcpyTime(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind)
    // {
    //     // Use CUDA events to accurately measure GPU memcpy time
    //     cudaEvent_t start, stop;
    //     cudaEventCreate(&start);
    //     cudaEventCreate(&stop);

    //     cudaEventRecord(start, 0);
    //     cudaMemcpy(dst, src, bytes, kind);
    //     cudaEventRecord(stop, 0);
    //     cudaEventSynchronize(stop);

    //     float ms = 0.0f;
    //     cudaEventElapsedTime(&ms, start, stop);

    //     cudaEventDestroy(start);
    //     cudaEventDestroy(stop);

    //     return static_cast<double>(ms);
    // }

    // Helper function to measure host-to-GPU cudaMemcpy time for given src pointer and input size (bytes)
    // Automatically allocates device memory, measures memcpy, and frees device memory.
    double measureH2DMemCopyTime(const void *src, size_t bytes)
    {

        void *d_dst = nullptr;
        cudaError_t err = cudaMalloc(&d_dst, bytes);
        if (err != cudaSuccess)
        {
            std::cerr << "cudaMalloc failed: " << cudaGetErrorString(err) << std::endl;
            return -1.0;
        }

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start, 0);

        err = cudaMemcpy(d_dst, src, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess)
        {
            std::cerr << "cudaMemcpy failed: " << cudaGetErrorString(err) << std::endl;
            cudaFree(d_dst);
            return -1.0;
        }

        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        cudaFree(d_dst);
        return static_cast<double>(ms);
    }
};

// Tuner class to manage all operation testers
class ParallelTuner
{
private:
    std::vector<std::unique_ptr<OperationTester>> testers;
    TuningConfig config;
    std::string output_dir;

public:
    ParallelTuner(const TuningConfig &cfg = TuningConfig())
        : config(cfg), output_dir(cfg.output_dir)
    {
        // Create output directory if it doesn't exist
        std::filesystem::create_directories(output_dir);
    }

    void addTester(std::unique_ptr<OperationTester> tester)
    {
        testers.push_back(std::move(tester));
    }

    void runAll()
    {
        for (auto &tester : testers)
        {
            tester->runAll();
            tester->saveResults();
        }
    }

    void printOptimalConfigs()
    {
        std::cout << "====== Optimal Configurations ======" << std::endl;
        for (const auto &tester : testers)
        {
            auto [threads, threshold] = tester->getOptimalConfig();
            auto gpu_threshold = tester->getGpuConfig();
            const auto &results = tester->getResults();
            if (!results.empty())
            {
                std::cout << ::toString(results[0].operation) << ":" << std::endl;
                std::cout << "  Optimal threads: " << threads << std::endl;
                std::cout << "  Optimal threshold: " << threshold << std::endl;
                // If threads == 1, threshold is not meaningful
                if (threads == 1)
                {
                    std::cout << "  (Note: threads == 1 means no parallelism)" << std::endl;
                }
                if (config.gpu_tuning)
                {
                    std::cout << "  GPU threshold(bytes): " << gpu_threshold << std::endl;
                }
                std::cout << std::endl;
            }
        }
    }

    void saveOptimalConfigs(const std::string &filename)
    {
        // Create directory if it doesn't exist
        std::filesystem::path filepath(filename);
        std::filesystem::create_directories(filepath.parent_path());

        std::ofstream outfile(filename);
        if (!outfile.is_open())
        {
            std::cerr << "Error: Cannot open output file " << filename << std::endl;
            return;
        }

        outfile << "Operation,OptimalThreads,OptimalThreshold" << (config.gpu_tuning ? ",GPUThreshold(bytes)" : "") << std::endl;

        for (const auto &tester : testers)
        {
            auto [threads, threshold] = tester->getOptimalConfig();
            auto gpu_threshold = tester->getGpuConfig();
            auto gpu_copy_size = config.gpu_tuning ? gpu_threshold : 0;
            const auto &results = tester->getResults();
            if (!results.empty())
            {
                outfile << ::toString(results[0].operation) << ","
                        << threads << ","
                        << threshold
                        << (config.gpu_tuning ? "," + std::to_string(gpu_copy_size) : "")
                        << std::endl;
            }
        }

        outfile.close();
    }

    // Generate a C++ header file with optimal configurations
    void generateConfigHeader(const std::string &filename = "optimized_thresholds.hpp")
    {
        std::string full_path = output_dir + "/" + filename;

        // Create directory if it doesn't exist
        std::filesystem::path filepath(full_path);
        std::filesystem::create_directories(filepath.parent_path());

        std::ofstream outfile(full_path);
        if (!outfile.is_open())
        {
            std::cerr << "Error: Cannot open output file " << full_path << std::endl;
            return;
        }

        // File header
        outfile << "#pragma once\n\n";
        outfile << "// Auto-generated optimal configurations for GLAP CPU operations\n";
        outfile << "// Generated on: " << getCurrentTimeString() << "\n\n";
        outfile << "#include <cstddef>  // for size_t\n\n";
        outfile << "#include <string>   // for std::string\n\n";
        outfile << "namespace GLAP {\n";
        // outfile << "namespace CPU {\n\n";

        // Operation-specific configurations
        outfile << "struct OptimizedThresholds {\n";

        // Default values in case an operation wasn't tested
        outfile << "    // Default values\n";
        outfile << "    static constexpr int default_threads = "
                << omp_get_max_threads() << ";\n";
        outfile << "    static constexpr size_t default_threshold = 1000;\n\n";

        // Write specific values for each operation
        outfile << "    // Operation-specific optimal values\n";
        for (const auto &tester : testers)
        {
            auto [threads, threshold] = tester->getOptimalConfig();
            const auto &results = tester->getResults();
            if (!results.empty())
            {
                std::string op_name = ::toString(results[0].operation);
                outfile << "    static constexpr int " << op_name << "_threads = "
                        << threads << ";\n";
                outfile << "    static constexpr size_t " << op_name << "_threshold = "
                        << threshold << ";\n";
            }
        }

        outfile << "};\n\n";

        // Helper function to get operation-specific thread count
        outfile << "// Helper to get optimal thread count for a specific operation\n";
        outfile << "inline int getOptimalThreads(const std::string& operation) {\n";
        outfile << "    if (false) {}\n";
        for (const auto &tester : testers)
        {
            const auto &results = tester->getResults();
            if (!results.empty())
            {
                std::string op_name = ::toString(results[0].operation);
                outfile << "    else if (operation == \"" << op_name << "\") {\n";
                outfile << "        return OptimizedThresholds::" << op_name << "_threads;\n";
                outfile << "    }\n";
            }
        }
        outfile << "    return OptimizedThresholds::default_threads;\n";
        outfile << "}\n\n";

        // Helper function to get operation-specific threshold
        outfile << "// Helper to get optimal threshold for a specific operation\n";
        outfile << "inline size_t getOptimalThreshold(const std::string& operation) {\n";
        outfile << "    if (false) {}\n";
        for (const auto &tester : testers)
        {
            const auto &results = tester->getResults();
            if (!results.empty())
            {
                std::string op_name = ::toString(results[0].operation);
                outfile << "    else if (operation == \"" << op_name << "\") {\n";
                outfile << "        return OptimizedThresholds::" << op_name << "_threshold;\n";
                outfile << "    }\n";
            }
        }
        outfile << "    return OptimizedThresholds::default_threshold;\n";
        outfile << "}\n\n";

        // Close namespaces
        // outfile << "} // namespace CPU\n";
        outfile << "} // namespace GLAP\n";

        outfile.close();
        std::cout << "Generated configuration header: " << full_path << std::endl;
    }

private:
    std::string getCurrentTimeString()
    {
        auto now = std::chrono::system_clock::now();
        auto time = std::chrono::system_clock::to_time_t(now);

        std::stringstream ss;
        ss << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S");
        return ss.str();
    }
};
