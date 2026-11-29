#pragma once
#include <dirent.h>
#include <boost/program_options.hpp>
#include <boost/algorithm/string.hpp>
#include <iostream>
#include <vector>
#include <omp.h>

#include "glap/cuda_base.cuh"
#include "glap/runtime_config.h"
// #include "bi_cuda_base.cuh"
#include "graph/types.h"
#include "glap/compressor/loader.h"

namespace po = boost::program_options;

// s
double timestamp()
{
    struct timeval tv;
    gettimeofday(&tv, 0);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

struct BenchmarkConfig : public GLAP::RuntimeConfig
{
    // ---- Basic Parameters ----
    std::string query_variant = "1";
    std::string sf = "1";
    bool cpu = false;
    bool gpu = false;
    bool auto_mode = false;
    uint32_t num_params = 30;
    std::string output_dir = "results"; // Base directory for query results
    std::string summary_dir = "";       // Base directory for summary files (defaults to output_dir)
    std::string summary_file = "";      // Explicit summary file path (optional)
    std::string run_label = "";         // Additional tag appended to output/summary directories
    bool placement_summary = false;     // Emit CPU/GPU placement summary for observed scheduling decisions
    int param_index = -1;               // Execute a single parameter by index when non-negative
    bool inline_output = false;         // Keep query output on stdout instead of redirecting to files
};

using Config = BenchmarkConfig;

Config cfg;

inline void applyRuntimeConfig(Config &cfg)
{
    if (cfg.cpu_parallel)
    {
        omp_set_dynamic(cfg.dynamic_threads ? 1 : 0);
        if (!cfg.dynamic_threads)
        {
            omp_set_num_threads(cfg.num_threads);
        }
    }
    else
    {
        omp_set_dynamic(0);
        omp_set_num_threads(1);
    }

    if (!cfg.gpu_streams)
    {
        cfg.num_streams = 1;
    }
}

inline void activateConfig(const Config &source_cfg)
{
    cfg = source_cfg;
    applyRuntimeConfig(cfg);
}

// Parse command line options
bool parseOptions(int argc, char **argv, Config &cfg)
{
    po::options_description desc("Allowed options");
    desc.add_options()("help,h", "show this help message")

        // ---- Basic Parameters ----
        ("query,q", po::value(&cfg.query_variant)->default_value(cfg.query_variant),
         "query variant")("sf,s", po::value(&cfg.sf)->default_value(cfg.sf),
                          "scale factor")("cpu", po::value(&cfg.cpu)->default_value(cfg.cpu)->implicit_value(true),
                                          "enable CPU")("no-cpu", po::bool_switch()->notifier([&](bool v)
                                                                                              { cfg.cpu = !v; }),
                                                        "disable CPU")("gpu", po::value(&cfg.gpu)->default_value(cfg.gpu)->implicit_value(true),
                                                                       "enable GPU")("no-gpu", po::bool_switch()->notifier([&](bool v)
                                                                                                                           { cfg.gpu = !v; }),
                                                                                     "disable GPU")("auto", po::bool_switch(&cfg.auto_mode)->default_value(cfg.auto_mode),
                                                                                                    "enable auto/hybrid execution mode")("params,p", po::value(&cfg.num_params)->default_value(cfg.num_params),
                                                                                                                                         "number of params")("output-dir,o", po::value(&cfg.output_dir)->default_value(cfg.output_dir),
                                                                                                                                                             "base directory for query results")("placement-summary", po::bool_switch(&cfg.placement_summary)->default_value(cfg.placement_summary),
                                                                                                                                                                                                 "emit placement_summary.csv with observed CPU/GPU placements by operation type")("param-index", po::value(&cfg.param_index)->default_value(cfg.param_index),
                                                                                                                                                                                                                                                                                  "execute a single parameter by zero-based index")("inline-output", po::bool_switch(&cfg.inline_output)->default_value(cfg.inline_output),
                                                                                                                                                                                                                                                                                                                                    "write query output to stdout instead of redirecting to result files")

        // ---- CPU Parallel Execution Parameters ----
        ("cpu-parallel", po::bool_switch(&cfg.cpu_parallel)->default_value(cfg.cpu_parallel),
         "enable CPU parallel execution")("dynamic-threads", po::bool_switch(&cfg.dynamic_threads)->default_value(cfg.dynamic_threads),
                                          "use dynamic number of threads")("threads,t", po::value(&cfg.num_threads)->default_value(cfg.num_threads),
                                                                           "number of CPU threads")("range-view", po::bool_switch(&cfg.range_view)->default_value(cfg.range_view),
                                                                                                    "enable range view optimization")
        // ---- GPU Streaming Parameters ----
        ("gpu-streams", po::value<bool>(&cfg.gpu_streams)->default_value(cfg.gpu_streams),
         "enable GPU streams (true/false, default: true)")("num-streams", po::value(&cfg.num_streams)->default_value(cfg.num_streams),
                                                           "number of CUDA streams for GPU pipeline")("stream-chunk-size", po::value<size_t>(&cfg.stream_chunk_size)->default_value(cfg.stream_chunk_size),
                                                                                                      "chunk size (in elements) per GPU stream")("pool-opt", po::value<bool>(&cfg.pool_optimization)->default_value(cfg.pool_optimization),
                                                                                                                                                 "enable memory pool optimization (true/false, default: true)")

        // ---- Parallel Processing Thresholds ----
        ("projection-threshold", po::value<size_t>(&cfg.threshold_projection)->default_value(cfg.threshold_projection),
         "minimum size for parallel projection")("filter-threshold", po::value<size_t>(&cfg.threshold_filter)->default_value(cfg.threshold_filter),
                                                 "minimum size for parallel filter")("groupby-threshold", po::value<size_t>(&cfg.threshold_groupby)->default_value(cfg.threshold_groupby),
                                                                                     "minimum size for parallel group-by")("aggregate-threshold", po::value<size_t>(&cfg.threshold_aggregate)->default_value(cfg.threshold_aggregate),
                                                                                                                           "minimum size for parallel aggregate")("topk-threshold", po::value<size_t>(&cfg.threshold_topk)->default_value(cfg.threshold_topk),
                                                                                                                                                                  "minimum size for parallel sorting/top-k")("traversal-threshold", po::value<size_t>(&cfg.threshold_traversal)->default_value(cfg.threshold_traversal),
                                                                                                                                                                                                             "minimum size for parallel graph traversal")("chunk-size", po::value<size_t>(&cfg.parallel_chunk_size)->default_value(cfg.parallel_chunk_size),
                                                                                                                                                                                                                                                          "chunk size for OpenMP scheduling")

        // ---- Rule Parameters ----
        ("block-size", po::value<size_t>(&cfg.block_size)->default_value(cfg.block_size),
         "CUDA block size")("sm-count", po::value<size_t>(&cfg.sm_count)->default_value(cfg.sm_count),
                            "number of SMs in the GPU")("trav-r-case1-gpu", po::value<double>(&cfg.traversal_r_case1_gpu)->default_value(cfg.traversal_r_case1_gpu),
                                                        "traversal r threshold for GPU case 1")("trav-r-case1-cpu", po::value<double>(&cfg.traversal_r_case1_cpu)->default_value(cfg.traversal_r_case1_cpu),
                                                                                                "traversal r threshold for CPU case 1")("trav-alpha", po::value<double>(&cfg.traversal_alpha)->default_value(cfg.traversal_alpha),
                                                                                                                                        "traversal alpha parameter");

    po::positional_options_description p;
    p.add("query", 1).add("sf", 1);

    po::variables_map vm;
    po::store(po::command_line_parser(argc, argv)
                  .options(desc)
                  .positional(p)
                  .run(),
              vm);

    if (vm.count("help"))
    {
        std::cout << desc << "\n";
        return false;
    }

    try
    {
        po::notify(vm);
    }
    catch (const po::error &e)
    {
        std::cerr << "Error: " << e.what() << "\n\n"
                  << desc << "\n";
        return false;
    }

    applyRuntimeConfig(cfg);

    return true;
}

// Set default configuration values
void setDefaultConfig(Config &cfg, bool amode = true, bool cmode = false, bool gmode = false)
{
    // ---- Basic Parameters ----
    cfg.query_variant = "1";
    cfg.sf = "10";
    cfg.cpu = cmode;
    cfg.gpu = gmode;
    cfg.auto_mode = amode;
    cfg.num_params = 30;
    cfg.output_dir = "results";
    cfg.summary_dir = "";
    cfg.summary_file = "";
    cfg.run_label = "";
    cfg.placement_summary = false;
    cfg.param_index = -1;
    cfg.inline_output = false;

    // ---- CPU Parallel Execution Parameters ----
    cfg.cpu_parallel = true;
    cfg.dynamic_threads = false;
    cfg.num_threads = 16;

    cfg.range_view = true;

    // ---- GPU Streaming Parameters ----
    cfg.gpu_streams = true;
    cfg.num_streams = 4;             // Number of CUDA streams for GPU pipeline
    cfg.stream_chunk_size = 1 << 20; // Chunk size (in elements) per stream (default: 1M)
    cfg.pool_optimization = true;    // Enable custom memory pool management

    // ---- Parallel Processing Thresholds ----
    // Minimum sizes for which parallel processing is used
    // 0 means no parallel processing is used
    cfg.threshold_projection = 0;   // For projection operations
    cfg.threshold_filter = 0;       // For filter operations
    cfg.threshold_groupby = 1000;   // For group-by operations
    cfg.threshold_aggregate = 500;  // For aggregate operations
    cfg.threshold_topk = 0;         // For sorting/top-k operations
    cfg.threshold_traversal = 1000; // For graph traversal operations
    cfg.parallel_chunk_size = 64;   // Default chunk size for scheduling

    // // GPU Device to Host Copy Speed (in bytes/ms)
    // cfg.copy_speed = 6000000;

    // // ---- Rule Parameters ----
    // cfg.block_size = 256;
    // cfg.sm_count = 82;
    // cfg.traversal_r_case1_gpu = 100.0;
    // cfg.traversal_r_case1_cpu = 40.0;
    // cfg.traversal_alpha = 400.0;
}

// Ovewrite this function to customize the output format
std::ostream &operator<<(std::ostream &os, const Config &c)
{
    os << "query_variant    = " << c.query_variant << "\n"
       << "sf               = " << c.sf << "\n"
       << "cpu              = " << std::boolalpha << c.cpu << "\n"
       << "gpu              = " << std::boolalpha << c.gpu << "\n"
       << "auto_mode        = " << std::boolalpha << c.auto_mode << "\n"
       << "num_params       = " << c.num_params << "\n"
       << "output_dir       = " << c.output_dir << "\n"
       << "summary_dir      = " << (c.summary_dir.empty() ? "(use output_dir)" : c.summary_dir) << "\n"
       << "summary_file     = " << (c.summary_file.empty() ? "(auto)" : c.summary_file) << "\n"
       << "run_label        = " << (c.run_label.empty() ? "(none)" : c.run_label) << "\n"
       << "placement_summary= " << std::boolalpha << c.placement_summary << "\n"
       << "param_index      = " << c.param_index << "\n"
       << "inline_output    = " << std::boolalpha << c.inline_output << "\n"
       << "cpu_parallel     = " << std::boolalpha << c.cpu_parallel << "\n"
       << "dynamic_threads  = " << std::boolalpha << c.dynamic_threads << "\n"
       << "num_threads      = " << c.num_threads << "\n"
       << "range_view       = " << std::boolalpha << c.range_view << "\n"
       << "gpu_streams      = " << std::boolalpha << c.gpu_streams << "\n"
       << "num_streams      = " << c.num_streams << "\n"
       << "stream_chunk_size= " << c.stream_chunk_size << "\n"
       << "pool_optimization= " << std::boolalpha << c.pool_optimization << "\n"
       << "threshold_proj   = " << c.threshold_projection << "\n"
       << "threshold_filter = " << c.threshold_filter << "\n"
       << "threshold_groupby= " << c.threshold_groupby << "\n"
       << "threshold_aggr   = " << c.threshold_aggregate << "\n"
       << "threshold_topk   = " << c.threshold_topk << "\n"
       << "threshold_trav   = " << c.threshold_traversal << "\n"
       << "chunk_size       = " << c.parallel_chunk_size << "\n"
       << "block_size       = " << c.block_size << "\n"
       << "sm_count         = " << c.sm_count << "\n"
       << "trav_r_case1_gpu = " << c.traversal_r_case1_gpu << "\n"
       << "trav_r_case1_cpu = " << c.traversal_r_case1_cpu << "\n"
       << "trav_alpha       = " << c.traversal_alpha << "\n";
    return os;
}

// Print the configuration
void printConfig(const Config &cfg)
{
    std::cout << "Current configuration:\n"
              << cfg << std::endl;
}

/* Parse command line arguments for SF and mode - default: sf1 gpu */
inline bool parseArguments(int argc, char *argv[], uint32_t &sf, bool &cpu, bool &gpu)
{
    if (argc == 1)
    {
        sf = 1;
        cpu = false;
        gpu = true;
    }
    else if (argc == 3)
    {
        std::string sf_str = argv[1];
        std::string mode = argv[2];
        sf = std::stoi(sf_str);
        if (strcasecmp(mode.c_str(), "cpu") == 0)
        {
            cpu = true;
            gpu = false;
        }
        else if (strcasecmp(mode.c_str(), "gpu") == 0)
        {
            cpu = false;
            gpu = true;
        }
        else if (strcasecmp(mode.c_str(), "both") == 0)
        {
            cpu = true;
            gpu = true;
        }
        else
        {
            printf("Invalid mode: %s\n", mode.c_str());
            return false;
        }
    }
    else
    {
        printf("Usage: %s SF cpu|gpu|both\n", argv[0]);
        return false;
    }
    return true;
}

inline bool parseQueryArguments(int argc, char *argv[], std::string &query_variant,
                                uint32_t &sf, bool &cpu, bool &gpu)
{
    if (argc == 4)
    {
        query_variant = argv[1];
        std::string sf_str = argv[2];
        std::string mode = argv[3];
        sf = std::stoi(sf_str);
        if (strcasecmp(mode.c_str(), "cpu") == 0)
        {
            cpu = true;
            gpu = false;
        }
        else if (strcasecmp(mode.c_str(), "gpu") == 0)
        {
            cpu = false;
            gpu = true;
        }
        else if (strcasecmp(mode.c_str(), "both") == 0)
        {
            cpu = true;
            gpu = true;
        }
        else
        {
            printf("Invalid mode: %s\n", mode.c_str());
            return false;
        }
    }
    else
    {
        printf("Usage: %s query_variant SF cpu|gpu|both\n", argv[0]);
        return false;
    }
    return true;
}

/* Function to print the initialization message
 * Example: print_init(sf)
 */
inline void print_init(std::string sf)
{
    printf("==== SF%s ====\n", sf.c_str());
}

/* Function to print the header of the output
 * Example: print_header("CPU", "BI1")
 */
inline void print_header(std::string cpuorgpu, std::string bi)
{
    printf("==== %s-based %s ====\n", cpuorgpu.c_str(), bi.c_str());
}

/* Function to print the time of the output
 * Example: print_time("CPU", "BI1", $time)
 */
inline void print_time(std::string cpuorgpu, std::string bi, double time)
{
    printf("%s-based %s time: %.6f s\n", cpuorgpu.c_str(), bi.c_str(), time);
    printf("\n");
}

/* Function to print the average time of the output
 * Example: print_avg_time("CPU", "BI1", $time_all, $num)
 */
inline void print_avg_time(std::string cpuorgpu, std::string bi, double time_all, uint32_t num)
{
    printf("%s-based %s time for all queries: %.6f s\n", cpuorgpu.c_str(), bi.c_str(), time_all);
    printf("Average %s-based %s time for each query: %.3f ms\n", cpuorgpu.c_str(), bi.c_str(), time_all * 1000 / num);
}

/*
 * Function to print the average CUDA timing result
 * Example: print_avg_cuda_time("AUTO", "BI1", time_all_ms, num);
 * time_all_ms: total elapsed time in milliseconds
 * num: number of queries
 */
inline void print_avg_cuda_time(const std::string &label, const std::string &bi, double time_all_ms, uint32_t num)
{
    printf("CUDA: %s-based %s time for all queries: %.3f ms\n", label.c_str(), bi.c_str(), time_all_ms);
    printf("CUDA: Average %s-based %s time for each query: %.3f ms\n", label.c_str(), bi.c_str(), time_all_ms / num);
}

/**
 * Prints the duration of a process and its individual steps.
 *
 * @param duration_all The total duration of the process in seconds.
 * @param name The name of the process.
 * @param durations A vector containing the durations of each step in seconds.
 * @param labels A vector containing the labels for each step.
 */
inline void print_duration(double duration_all, std::string name,
                           const std::vector<double> &durations,
                           const std::vector<std::string> &labels)
{
    // Ensure the durations and labels have the same size
    if (durations.size() != labels.size())
    {
        printf("Error: durations and labels size mismatch.\n");
        return;
    }

    // Print duration[0] as the whole duration
    printf("%s: %.6f ms\n", name.c_str(), duration_all * 1000);

    // Print each step's percentage and duration
    for (size_t i = 0; i < durations.size(); ++i)
    {
        printf(" [%5.2f%%] %s: %.6f ms\n", durations[i] / duration_all * 100,
               labels[i].c_str(), durations[i] * 1000);
    }
    printf("\n");
}

/**
 * @brief Prints the duration of each step in a computation.
 *
 * This function takes in a vector of durations and a vector of labels, and
 * prints the duration of each step as a percentage of the total duration and in ms.
 * It also prints the value of the duration_param parameter in ms.
 *
 * @param durations The vector of durations for each step.
 * @param labels The vector of labels for each step.
 * @param duration_param The total duration of the computation.
 */
inline void print_duration_inner(const std::vector<double> &durations,
                                 const std::vector<std::string> &labels,
                                 double duration_param)
{
    print_duration(duration_param, "duration_param", durations, labels);
}

/**
 * @brief Prints the duration of CPU operations.
 *
 * This function prints the duration of CPU operations given a vector of durations,
 * a vector of labels, and a duration parameter.
 *
 * @param durations The vector of durations.
 * @param labels The vector of labels.
 * @param duration_param The duration parameter.
 */
inline void print_duration_cpu_inner(const std::vector<double> &durations,
                                     const std::vector<std::string> &labels,
                                     double duration_param)
{
    print_duration_inner(durations, labels, duration_param);
}

/**
 * @brief Prints the duration of GPU operations.
 *
 * This function prints the duration of GPU operations given a vector of durations,
 * a vector of labels, and a duration parameter.
 *
 * @param durations The vector of durations.
 * @param labels The vector of labels.
 * @param duration_param The duration parameter.
 */
inline void print_duration_gpu_inner(const std::vector<double> &durations,
                                     const std::vector<std::string> &labels,
                                     double duration_param)
{
    print_duration_inner(durations, labels, duration_param);
}

/**
 * @brief Prints the duration of CPU-based operations.
 *
 * This function prints the duration of CPU-based operations, including the total duration,
 * the duration of memory allocation, the estimated duration for all parameters, and the
 * estimated duration for each parameter.
 *
 * @param name The name of the operation.
 * @param num The number of parameters.
 * @param duration_cpu The total duration of the CPU-based operation.
 * @param duration_malloc The duration of memory allocation.
 */
inline void print_duration_cpu_outer(std::string name, uint32_t num, double duration_cpu, double duration_malloc)
{
    double duration_estimated_all = duration_cpu - duration_malloc;
    printf("CPU-based %s time for all queries: %.6f ms\n", name.c_str(), duration_cpu * 1000);
    printf(" malloc: %.6f ms\n", duration_malloc * 1000);
    printf(" Estimated time for all parameters: %.6f ms\n", duration_estimated_all * 1000);
    printf(" Estimated time for each parameter: %.6f ms\n", duration_estimated_all * 1000 / num);
    printf("\n");
}

/**
 * @brief Prints the duration of GPU-based operations along with other parameters.
 *
 * This function prints the duration of GPU-based operations, including the time taken for memory allocation, data copying, and memory deallocation.
 * It also calculates and prints the estimated time for all parameters and the estimated time for each parameter.
 *
 * @param name The name of the operation.
 * @param num The number of elements processed.
 * @param duration_gpu The duration of the GPU-based operation in seconds.
 * @param duration_malloc_cpy The duration of memory allocation and data copying in seconds.
 * @param duration_free The duration of memory deallocation in seconds.
 */
inline void print_duration_gpu_outer(std::string name, uint32_t num, double duration_gpu, double duration_malloc_cpy, double duration_free)
{
    double duration_estimated_all = duration_gpu - duration_malloc_cpy;
    printf("GPU-based %s time for: %.6f ms\n", name.c_str(), duration_gpu * 1000);
    printf(" malloc_cpy: %.6f ms\n", duration_malloc_cpy * 1000);
    printf(" free: %.6f ms\n", duration_free * 1000);
    printf(" Estimated time for all parameters: %.6f ms\n", duration_estimated_all * 1000);
    printf(" Estimated time for each parameter: %.6f ms\n", duration_estimated_all * 1000 / num);
    printf("\n");
}
