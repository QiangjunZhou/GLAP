#pragma once
#include "parallel_tuner.hpp"
#include <fstream>

// Test implementation for the Filter operation
class FilterTester : public OperationTester
{
private:
    IntVectorGenerator data_generator;
    Operation op_type;

    // Save results to CSV file
    void saveResult(std::string output_file, TuningResult result, double selectivity)
    {
        // Create directory if it doesn't exist
        std::filesystem::path filepath(output_file);
        std::filesystem::create_directories(filepath.parent_path());

        std::ofstream outfile(output_file, std::ios::app);
        if (!outfile.is_open())
        {
            std::cerr << "Error: Cannot open output file " << output_file << std::endl;
            return;
        }

        // // Write header
        // outfile << TuningResult::csvHeader() << ",selectivity" << std::endl;

        // Write data
        outfile << result.toCSV() << "," << selectivity << std::endl;

        // for (const auto &result : results)
        // {
        //     outfile << result.toCSV() << "," << selectivity << std::endl;
        // }

        outfile.close();
    }

public:
    FilterTester(
        const TuningConfig &cfg,
        const std::string &outfile)
        : OperationTester(cfg.input_sizes, cfg.thread_counts, cfg.thresholds, outfile,
                          cfg.repetitions, cfg.validate_results, cfg.max_test_time_ms,
                          cfg.gpu_tuning),
          data_generator(1, 1000),
          op_type(Operation::Filter) {}

    void runAll() override
    {
        std::cout << "Running Filter tests..." << std::endl;

        for (size_t size : input_sizes)
        {
            for (int threads : thread_counts)
            {
                for (size_t threshold : thresholds)
                {
                    // Skip if threshold >= size
                    if (threshold >= size)
                        continue;

                    for (double selectivity = 0.1; selectivity <= 1.0; selectivity += 0.1)
                    {
                        TuningResult result = runTestWithSelectivity(size, threads, threshold, selectivity);
                        results.push_back(result);

                        // auto output_file_tmp = output_file + "tmp";
                        // saveResult(output_file_tmp, result, selectivity);
                    }

                    // // Print progress
                    // std::cout << "Filter: size=" << size
                    //           << ", threads=" << threads
                    //           << ", threshold=" << threshold
                    //           << ", speedup=" << result.speedup()
                    //           << ", correct=" << (result.correct ? "yes" : "no")
                    //           << std::endl;
                }
            }
        }
    }

    std::function<bool(const int &)> make_predicate(double selectivity)
    {
        int mod = static_cast<int>(1.0 / selectivity);
        return [mod](const int &v)
        {
            return v % mod == 0;
        };
    }

    TuningResult runTest(size_t input_size, int num_threads, size_t threshold) override
    {
        return runTestWithSelectivity(input_size, num_threads, threshold);
    }

    TuningResult runTestWithSelectivity(size_t input_size, int num_threads, size_t threshold, double selectivity = 0.5)
    {
        TuningResult result;
        result.operation = op_type;
        result.input_size = input_size;
        result.num_threads = num_threads;
        result.threshold = threshold;
        result.correct = true;

        // Generate test data
        std::vector<int> input_data = data_generator.generate(input_size);

        // Set up predicate function - filter even numbers
        std::function<bool(const int &)> predicate = make_predicate(selectivity);

        // Define result variables upfront
        std::vector<int> seq_result, par_result;

        // Save original configuration
        bool original_parallel = cfg.cpu_parallel;
        size_t original_threshold = cfg.threshold_filter;
        int original_threads = omp_get_num_threads();

        // ----- PERFORMANCE MEASUREMENT -----

        // Force sequential execution for baseline
        cfg.cpu_parallel = false;

        // Measure sequential time
        result.seq_time = measureAverageTime([&]()
                                             { seq_result = GLAP::CPU::Filter(input_data, predicate); });

        // Set parallel configuration for this test
        cfg.cpu_parallel = true;
        cfg.threshold_filter = threshold;
        omp_set_num_threads(num_threads);

        // Measure parallel time
        result.par_time = measureAverageTime([&]()
                                             { par_result = GLAP::CPU::Filter(input_data, predicate); });

        // ----- VALIDATION -----

        // Verify correctness after performance measurement
        if (validate)
        {
            // For Filter, we need to sort results first since order may differ
            std::sort(seq_result.begin(), seq_result.end());
            std::sort(par_result.begin(), par_result.end());

            // Check if results match as sets
            result.correct = (seq_result == par_result);

            // If results don't match, save them to files for debugging
            if (!result.correct)
            {
                saveMismatchedResults("Filter", input_size, num_threads, threshold,
                                      seq_result, par_result, &input_data);
            }
        }

        // Restore original configuration
        cfg.cpu_parallel = original_parallel;
        cfg.threshold_filter = original_threshold;
        omp_set_num_threads(original_threads);

        // ----- GPU MEASUREMENT -----
        if (gpu_tuning)
        {
            result.gpu_copy_time = measureH2DMemCopyTime(input_data.data(), input_size * sizeof(int));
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