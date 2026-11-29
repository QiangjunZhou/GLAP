#include <iostream>
#include <string>
#include <filesystem>
#include <boost/program_options.hpp>

#include "parallel_tuner.hpp"
#include "projection_tester.hpp"
#include "filter_tester.hpp"
#include "groupby_tester.hpp"
#include "aggregate_tester.hpp"
#include "topk_tester.hpp"
#include "traversal_tester.hpp"

namespace po = boost::program_options;

// Main function for parallel tuning
int main(int argc, char *argv[])
{
    // Parse command line options
    po::options_description desc("Parallel Tuner Options");
    desc.add_options()("help,h", "Show help message")("output-dir,o", po::value<std::string>()->default_value("./tuning_results"), "Output directory for results")("min-threads,t", po::value<int>()->default_value(1), "Minimum number of threads to test")("max-threads,T", po::value<int>()->default_value(16), "Maximum number of threads to test")("min-size,s", po::value<size_t>()->default_value(100), "Minimum input size to test")("max-size,S", po::value<size_t>()->default_value(1000000), "Maximum input size to test")("size-step,x", po::value<int>()->default_value(10), "Multiplier between input sizes")("min-threshold,l", po::value<size_t>()->default_value(100), "Minimum threshold to test")("max-threshold,L", po::value<size_t>()->default_value(100000), "Maximum threshold to test")("threshold-step,X", po::value<int>()->default_value(5), "Multiplier between thresholds")("operations,p", po::value<std::vector<std::string>>()->multitoken(), "Operations to test (default: all)")("repetitions,r", po::value<int>()->default_value(3), "Number of repetitions for each test")("validate,v", po::value<bool>()->default_value(true), "Validate results against sequential execution")("timeout,m", po::value<double>()->default_value(10000.0), "Maximum execution time for a test in milliseconds")("gpu-tuning,g", po::value<bool>()->default_value(false), "Enable GPU threshold tuning")("gpu-id,G", po::value<int>()->default_value(0), "GPU device ID for tuning");

    po::variables_map vm;
    try
    {
        po::store(po::parse_command_line(argc, argv, desc), vm);
        po::notify(vm);

        if (vm.count("help"))
        {
            std::cout << desc << std::endl;
            return 0;
        }
    }
    catch (const po::error &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        std::cerr << desc << std::endl;
        return 1;
    }

    // Configure tuning parameters
    TuningConfig config;

    // Override configuration from command line options
    if (argc > 1)
    {
        config.output_dir = vm["output-dir"].as<std::string>();
        config.repetitions = vm["repetitions"].as<int>();
        config.validate_results = vm["validate"].as<bool>();
        config.max_test_time_ms = vm["timeout"].as<double>();

        // Generate thread counts to test
        int min_threads = vm["min-threads"].as<int>();
        int max_threads = vm["max-threads"].as<int>();
        int system_threads = omp_get_max_threads();

        // Adjust max_threads if it exceeds system limits
        if (max_threads > system_threads)
        {
            max_threads = system_threads;
            std::cout << "Warning: max_threads exceeds system limit, reduced to " << max_threads << std::endl;
        }

        config.thread_counts.clear();

        // Add powers of 2 and system max
        for (int i = 1; i <= max_threads; i *= 2)
        {
            if (i >= min_threads)
            {
                config.thread_counts.push_back(i);
            }
        }

        // Add max_threads if not already included
        if (max_threads > 1 && (config.thread_counts.empty() || config.thread_counts.back() != max_threads))
        {
            config.thread_counts.push_back(max_threads);
        }
        // Add system max if not already included
        if (system_threads > 1 && (config.thread_counts.empty() || config.thread_counts.back() != system_threads))
        {
            config.thread_counts.push_back(system_threads);
        }

        // Generate input sizes to test
        size_t min_size = vm["min-size"].as<size_t>();
        size_t max_size = vm["max-size"].as<size_t>();
        int size_step = vm["size-step"].as<int>();

        config.input_sizes.clear();
        for (size_t size = min_size; size <= max_size; size *= size_step)
        {
            // half size
            config.input_sizes.push_back(size / 2);
            config.input_sizes.push_back(size);
        }

        // Generate thresholds to test
        size_t min_threshold = vm["min-threshold"].as<size_t>();
        size_t max_threshold = vm["max-threshold"].as<size_t>();
        int threshold_step = vm["threshold-step"].as<int>();

        config.thresholds.clear();
        for (size_t threshold = min_threshold; threshold <= max_threshold; threshold *= threshold_step)
        {
            // half threshold
            config.thresholds.push_back(threshold / 2);
            config.thresholds.push_back(threshold);
        }

        // Add GPU tuning config
        config.gpu_tuning = vm["gpu-tuning"].as<bool>();
        config.gpu_id = vm["gpu-id"].as<int>();
    }

    // Initialize tuner with configuration
    ParallelTuner tuner(config);

    // Check which operations to test
    std::vector<Operation> ops_to_test;
    if (vm.count("operations"))
    {
        std::vector<std::string> op_names = vm["operations"].as<std::vector<std::string>>();
        for (const auto &name : op_names)
        {
            if (name == "ProjectionWithIndex")
                ops_to_test.push_back(Operation::ProjectionWithIndex);
            else if (name == "Filter")
                ops_to_test.push_back(Operation::Filter);
            else if (name == "GroupBy")
                ops_to_test.push_back(Operation::GroupBy);
            else if (name == "GroupByCustomHash")
                ops_to_test.push_back(Operation::GroupByCustomHash);
            else if (name == "AggregateCount")
                ops_to_test.push_back(Operation::AggregateCount);
            else if (name == "AggregateVector")
                ops_to_test.push_back(Operation::AggregateVector);
            else if (name == "AggregateExplicit")
                ops_to_test.push_back(Operation::AggregateExplicit);
            // else if (name == "AggregateMap")
            //     ops_to_test.push_back(Operation::AggregateMap);
            else if (name == "TopK")
                ops_to_test.push_back(Operation::TopK);
            // else if (name == "GetRangesFromIndex")
            //     ops_to_test.push_back(Operation::GetRangesFromIndex);
            // else if (name == "Traversal")
            //     ops_to_test.push_back(Operation::Traversal);
            else if (name == "TraversalEdges")
                ops_to_test.push_back(Operation::TraversalEdges);
            else
                std::cerr << "Warning: Unknown operation '" << name << "'" << std::endl;
        }
    }
    else
    {
        std::cout << "No operations specified, testing all operations" << std::endl;
        // Test all operations
        ops_to_test = {
            // Operation::ProjectionWithIndex,
            // Operation::Filter,
            // Operation::GroupBy,
            // Operation::GroupByCustomHash,
            // Operation::AggregateCount,
            // Operation::AggregateVector, // Same as AggregateExplicit
            // Operation::AggregateExplicit,
            // Operation::AggregateMap,
            Operation::TopK,
            // Operation::GetRangesFromIndex,
            // Operation::Traversal,
            // Operation::TraversalEdges
        };
    }

    // Add testers for selected operations
    for (const auto &op : ops_to_test)
    {
        std::string out_file = config.output_dir + "/" + toString(op) + ".csv";

        switch (op)
        {
        case Operation::ProjectionWithIndex:
            tuner.addTester(std::make_unique<ProjectionWithIndexTester>(
                config, out_file));
            break;
        case Operation::Filter:
            tuner.addTester(std::make_unique<FilterTester>(
                config, out_file));
            break;
        case Operation::GroupBy:
            tuner.addTester(std::make_unique<GroupByTester>(
                config, out_file));
            break;
        case Operation::GroupByCustomHash:
            tuner.addTester(std::make_unique<GroupByCustomHashTester>(
                config, out_file));
            break;
        case Operation::AggregateCount:
            tuner.addTester(std::make_unique<AggregateCountTester>(
                config, out_file));
            break;
        case Operation::AggregateVector:
            tuner.addTester(std::make_unique<AggregateVectorTester>(
                config, out_file));
            break;
        case Operation::AggregateExplicit:
            tuner.addTester(std::make_unique<AggregateExplicitTester>(
                config, out_file));
            break;
        case Operation::TopK:
            tuner.addTester(std::make_unique<TopKTester>(
                config, out_file));
            break;
        case Operation::TraversalEdges:
            tuner.addTester(std::make_unique<TraversalEdgesTester>(
                config, out_file));
            break;
        default:
            std::cerr << "Warning[Tester]: Unknown operation " << static_cast<int>(op) << std::endl;
            break;
        }
    }

    // Run all tests
    std::cout << "Starting parallel tuning with:" << std::endl;
    std::cout << "  Thread counts: ";
    for (const auto &t : config.thread_counts)
        std::cout << t << " ";
    std::cout << std::endl;

    std::cout << "  Input sizes: ";
    for (const auto &s : config.input_sizes)
        std::cout << s << " ";
    std::cout << std::endl;

    std::cout << "  Thresholds: ";
    for (const auto &t : config.thresholds)
        std::cout << t << " ";
    std::cout << std::endl;

    std::cout << "  Operations: ";
    for (const auto &op : ops_to_test)
        std::cout << toString(op) << " ";

    std::cout << std::endl
              << std::endl;

    // Create output directory
    std::filesystem::create_directories(config.output_dir);

    // Run all tests
    tuner.runAll();

    // Print and save results
    tuner.printOptimalConfigs();
    tuner.saveOptimalConfigs(config.output_dir + "/optimal_configs.csv");
    // tuner.generateConfigHeader();

    // std::cout << "Tuning completed. Results saved to " << config.output_dir << std::endl;

    return 0;
}
