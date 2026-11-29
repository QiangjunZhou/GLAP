#pragma once
#include "parallel_tuner.hpp"
#include <fstream>

struct TraversalItem
{
    int src;
    int dst;

    TraversalItem() : src(0), dst(0) {}
    TraversalItem(int s, int d) : src(s), dst(d) {}

    // operator<<
    friend std::ostream &operator<<(std::ostream &os, const TraversalItem &item)
    {
        os << "(" << item.src << ", " << item.dst << ")";
        return os;
    }
};

// Tester class for TraversalEdges operation using EdgeCSR
class TraversalEdgesTester : public OperationTester
{
private:
    CSRGenerator csr_generator;
    double edge_per_vertex_ratio; // Number of edges per vertex
    Operation op_type;

public:
    TraversalEdgesTester(
        const TuningConfig &cfg,
        const std::string &outfile,
        double ratio = 5.0)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          edge_per_vertex_ratio(ratio),
          op_type(Operation::TraversalEdges) {}

    void runAll() override
    {
        std::cout << "Running TraversalEdges tests..." << std::endl;
        for (size_t size : input_sizes)
        {
            for (int threads : thread_counts)
            {
                for (size_t threshold : thresholds)
                {
                    if (threshold >= size)
                        continue;

                    TuningResult result = runTest(size, threads, threshold);
                    results.push_back(result);
                }
            }
        }
    }

    TuningResult runTest(size_t num_vertices, int num_threads, size_t threshold) override
    {
        TuningResult result;
        result.operation = op_type;
        result.input_size = num_vertices;
        result.num_threads = num_threads;
        result.threshold = threshold;
        result.correct = true;

        // Generate test EdgeCSR data
        size_t edges_per_vertex = static_cast<size_t>(edge_per_vertex_ratio);
        EdgeCSR csr = csr_generator.generate(num_vertices, edges_per_vertex);

        // Lambda filters always return true for testing
        auto srcFilter = [&](int src)
        { return true; };
        // { return src < num_vertices * 0.1; };
        auto dstFilter = [&](int dst)
        { return true; };
        // Processing lambda just stores results for validation
        std::vector<TraversalItem> seq_result, par_result;
        auto process = [&](int src, int dst)
        {
            return TraversalItem(src, dst);
        };
        auto process_par = [&](int src, int dst)
        {
            return TraversalItem(src, dst);
        };

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_traversal;
        int original_threads = omp_get_num_threads();

        // ----- SEQUENTIAL MEASUREMENT -----
        cfg.cpu_parallel = false;
        result.seq_time = measureAverageTime([&]()
                                             { seq_result = GLAP::CPU::TraversalEdges(
                                                   csr, 0, num_vertices, // EdgeCSR, begin, end
                                                   srcFilter, dstFilter, process, num_vertices); });

        // ----- PARALLEL MEASUREMENT -----
        cfg.cpu_parallel = true;
        cfg.threshold_traversal = threshold;
        omp_set_num_threads(num_threads);

        result.par_time = measureAverageTime([&]()
                                             { par_result = GLAP::CPU::TraversalEdges(
                                                   csr, 0, num_vertices,
                                                   srcFilter, dstFilter, process_par, num_vertices); });

        // ----- VALIDATION -----
        if (validate)
        {
            // Check result size only (for most TraversalEdges, order may differ)
            result.correct = (seq_result.size() == par_result.size());
            if (!result.correct)
            {
                saveMismatchedResults("TraversalEdges", num_vertices, num_threads, threshold,
                                      seq_result, par_result);
            }
        }

        // Restore previous configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_traversal = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_time += measureH2DMemCopyTime(csr.offset.data(), csr.offset.size() * sizeof(csr.offset[0]));
            result.gpu_copy_time += measureH2DMemCopyTime(csr.value.data(), csr.value.size() * sizeof(csr.value[0]));
            result.gpu_copy_size = csr.offset.size() * sizeof(csr.offset[0]) + csr.value.size() * sizeof(csr.value[0]);
        }
        else
        {
            result.gpu_copy_time = 0.0;
            result.gpu_copy_size = 0;
        }

        return result;
    }
};
