// query.h

#ifndef QUERY_H
#define QUERY_H

#include "graph/utils.h"
#include "graph/ops.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "glap_bi/ldbc_bi/queries.h"

namespace GLAP
{
    namespace Output
    {
        namespace fs = std::filesystem;

        inline fs::path build_output_dir(const Config &cfg)
        {
            fs::path dir = cfg.output_dir.empty() ? fs::path("test") : fs::path(cfg.output_dir);
            if (!cfg.run_label.empty())
            {
                dir /= cfg.run_label;
            }
            fs::create_directories(dir);
            return dir;
        }

        inline fs::path build_summary_path(const Config &cfg, const fs::path &output_dir)
        {
            if (!cfg.summary_file.empty())
            {
                fs::path explicit_path(cfg.summary_file);
                if (!explicit_path.parent_path().empty())
                {
                    fs::create_directories(explicit_path.parent_path());
                }
                return explicit_path;
            }

            fs::path summary_dir = cfg.summary_dir.empty() ? output_dir : fs::path(cfg.summary_dir);
            if (!cfg.summary_dir.empty() && !cfg.run_label.empty())
            {
                summary_dir /= cfg.run_label;
            }
            fs::create_directories(summary_dir);
            return summary_dir / "summary.csv";
        }

        inline fs::path build_placement_summary_path(const Config &cfg, const fs::path &output_dir)
        {
            fs::path summary_dir = cfg.summary_dir.empty() ? output_dir : fs::path(cfg.summary_dir);
            if (!cfg.summary_dir.empty() && !cfg.run_label.empty())
            {
                summary_dir /= cfg.run_label;
            }
            fs::create_directories(summary_dir);
            return summary_dir / "placement_summary.csv";
        }

        inline std::string toLower(std::string value)
        {
            std::transform(value.begin(), value.end(), value.begin(),
                           [](unsigned char c)
                           { return static_cast<char>(std::tolower(c)); });
            return value;
        }

        class SummaryWriter
        {
        public:
            SummaryWriter(const Config &cfg,
                          const std::string &bi_tag,
                          const std::string &a_b,
                          const fs::path &output_dir,
                          uint32_t num_params)
                : cfg_(cfg), bi_tag_(bi_tag), a_b_(a_b), output_dir_(output_dir), num_params_(num_params)
            {
                summary_path_ = build_summary_path(cfg_, output_dir_);
                if (!summary_path_.empty())
                {
                    static std::unordered_set<std::string> cleared_paths;
                    std::string key = summary_path_.string();
                    bool cleared_now = false;

                    // Clear existing data once per process per summary file to start fresh
                    if (cleared_paths.insert(key).second)
                    {
                        std::ofstream clear_file(summary_path_, std::ios::trunc);
                        cleared_now = true;
                    }

                    needs_header_ = cleared_now || !fs::exists(summary_path_);
                }
            }

            std::string make_result_path(const std::string &mode, const std::string &suffix = "result") const
            {
                std::string filename = bi_tag_ + a_b_ + "_" + toLower(mode) + "." + suffix;
                return (output_dir_ / filename).string();
            }

            void append(const std::string &mode,
                        double total_time_s,
                        std::optional<double> cuda_ms = std::nullopt)
            {
                if (summary_path_.empty())
                {
                    return;
                }

                std::ofstream out(summary_path_, std::ios::app);
                if (!out.is_open())
                {
                    std::cerr << "Failed to open summary file: " << summary_path_ << std::endl;
                    return;
                }

                if (needs_header_)
                {
                    out << "run_label,query,mode,sf,num_params,cpu_parallel,dynamic_threads,num_threads,range_view,gpu_streams,num_streams,pool_optimization,time_total_s,avg_per_query_ms,cuda_total_ms\n";
                    needs_header_ = false;
                }

                double avg_ms = (num_params_ == 0) ? 0.0 : (total_time_s * 1000.0 / num_params_);

                out << (cfg_.run_label.empty() ? "default" : cfg_.run_label) << ","
                    << bi_tag_ << a_b_ << ","
                    << mode << ","
                    << cfg_.sf << ","
                    << cfg_.num_params << ","
                    << (cfg_.cpu_parallel ? "true" : "false") << ","
                    << (cfg_.dynamic_threads ? "true" : "false") << ","
                    << cfg_.num_threads << ","
                    << (cfg_.range_view ? "true" : "false") << ","
                    << (cfg_.gpu_streams ? "true" : "false") << ","
                    << cfg_.num_streams << ","
                    << (cfg_.pool_optimization ? "true" : "false") << ","
                    << std::fixed << std::setprecision(6) << total_time_s << ","
                    << std::setprecision(3) << avg_ms << ",";

                if (cuda_ms.has_value())
                {
                    out << std::setprecision(3) << cuda_ms.value();
                }
                else
                {
                    out << "N/A";
                }

                out << "\n";
            }

        private:
            const Config &cfg_;
            std::string bi_tag_;
            std::string a_b_;
            fs::path output_dir_;
            fs::path summary_path_;
            bool needs_header_{false};
            uint32_t num_params_{0};
        };

        class PlacementSummaryWriter
        {
        public:
            PlacementSummaryWriter(const Config &cfg,
                                   const std::string &bi_tag,
                                   const std::string &a_b,
                                   const fs::path &output_dir)
                : cfg_(cfg), query_name_(bi_tag + a_b)
            {
                summary_path_ = build_placement_summary_path(cfg_, output_dir);
                static std::unordered_set<std::string> initialized_paths;
                const std::string key = summary_path_.string();
                needs_header_ = initialized_paths.insert(key).second;
                if (needs_header_)
                {
                    std::ofstream clear_file(summary_path_, std::ios::trunc);
                    if (clear_file.is_open())
                    {
                        clear_file << "run_label,query,mode,sf,param_index,op_type,cpu_count,gpu_count,total_count,gpu_ratio,cpu_ratio\n";
                    }
                }
            }

            void append(const std::string &mode, const GLAP::Hybrid::PlacementSummary &summary)
            {
                if (summary.empty())
                {
                    return;
                }

                std::ofstream out(summary_path_, std::ios::app);
                if (!out.is_open())
                {
                    std::cerr << "Failed to open placement summary file: " << summary_path_ << std::endl;
                    return;
                }

                for (std::size_t op_idx = 0; op_idx < static_cast<std::size_t>(GLAP::Hybrid::OperationType::Count); ++op_idx)
                {
                    const auto op_type = static_cast<GLAP::Hybrid::OperationType>(op_idx);
                    const auto &count = summary.get(op_type);
                    const auto total = count.total_count();
                    if (total == 0)
                    {
                        continue;
                    }

                    out << (cfg_.run_label.empty() ? "default" : cfg_.run_label) << ","
                        << query_name_ << ","
                        << mode << ","
                        << cfg_.sf << ","
                        << cfg_.param_index << ","
                        << GLAP::Hybrid::to_string(op_type) << ","
                        << count.cpu_count << ","
                        << count.gpu_count << ","
                        << total << ","
                        << std::fixed << std::setprecision(6) << count.gpu_ratio() << ","
                        << std::fixed << std::setprecision(6) << count.cpu_ratio() << "\n";
                }
            }

        private:
            const Config &cfg_;
            std::string query_name_;
            fs::path summary_path_;
            bool needs_header_{false};
        };
    } // namespace Output

    namespace Service
    {
        struct QueryRunMetrics
        {
            double param_prepare_s{0.0};
            double precomputation_s{0.0};
            double engine_time_s{0.0};
            double result_serialize_s{0.0};
            double service_total_s{0.0};
            double cuda_total_ms{0.0};
            std::string mode;
        };
    } // namespace Service

    namespace Execution
    {
        struct NoRuntime
        {
        };

        template <typename QueryModule>
        struct QueryRuntimeState
        {
            GLAP::Hybrid::Scheduler scheduler;
            typename QueryModule::Runtime runtime{};
            bool initialized{false};
        };
    } // namespace Execution

} // namespace GLAP

// Base Adapter Template with default empty methods
template <typename QueryModule>
struct BaseAdapter
{
    using Param = void;
    using Runtime = GLAP::Execution::NoRuntime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return QueryModule::readParams(sf, params, a_b);
    }
    static bool loadGraphWithTime(std::string sf, BI::Graph &graph)
    {
        return QueryModule::loadGraphWithTime(sf, graph);
    }

    void cpu(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        QueryModule::cpu(cfg, scheduler, graph, params);
    }
    double gpu(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return QueryModule::gpu(cfg, scheduler, graph, params);
    }
    double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return QueryModule::auto_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &, BI::Graph &, Runtime &) {}
    static void release_runtime(Runtime &) {}
    static double auto_exec_with_runtime(const Config &cfg,
                                         GLAP::Hybrid::Scheduler &scheduler,
                                         BI::Graph &graph,
                                         std::vector<Param> &params,
                                         Runtime &)
    {
        return QueryModule::auto_exec(cfg, scheduler, graph, params);
    }

    // Default empty methods for precompute
    static void precompute_cpu(BI::Graph &graph) {}
    static void precompute_gpu(BI::Graph &graph) {}
    static void precompute_auto(BI::Graph &graph)
    {
        // // Default implementation: use GPU precomputation
        // QueryModule::precompute_gpu(graph);
    }
};

// BI1 Query
struct BI1Adapter : public BaseAdapter<BI1Adapter>
{
    using Param = BI1::Param;
    using Runtime = BI1::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI1::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI1::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime)
    {
        BI1::initRuntime(cfg, graph, runtime);
    }

    static void release_runtime(Runtime &runtime)
    {
        BI1::releaseRuntime(runtime);
    }

    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI1::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI2 Query
struct BI2Adapter : public BaseAdapter<BI2Adapter>
{
    using Param = BI2::Param;
    using Runtime = BI2::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI2::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI2::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI2::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI2::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI2::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI3 Query
struct BI3Adapter : public BaseAdapter<BI3Adapter>
{
    using Param = BI3::Param;
    using Runtime = BI3::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI3::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI3::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI3::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI3::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI3::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI4 Query
struct BI4Adapter : public BaseAdapter<BI4Adapter>
{
    using Param = BI4::Param;
    using Runtime = BI4::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI4::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI4::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI4::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI4::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI4::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }

    static void precompute_auto(BI::Graph &graph)
    {
        BI4::precompute(graph);
    }
};

// BI5 Query
struct BI5Adapter : public BaseAdapter<BI5Adapter>
{
    using Param = BI5::Param;
    using Runtime = BI5::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI5::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI5::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI5::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI5::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI5::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI6 Query
struct BI6Adapter : public BaseAdapter<BI6Adapter>
{
    using Param = BI6::Param;
    using Runtime = BI6::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI6::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI6::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI6::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI6::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI6::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }

    static void precompute_auto(BI::Graph &graph)
    {
        BI6::precompute(graph);
    }
};

// BI7 Query
struct BI7Adapter : public BaseAdapter<BI7Adapter>
{
    using Param = BI7::Param;
    using Runtime = BI7::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI7::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI7::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI7::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI7::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI7::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI8 Query
struct BI8Adapter : public BaseAdapter<BI8Adapter>
{
    using Param = BI8::Param;
    using Runtime = BI8::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI8::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI8::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI8::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI8::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI8::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI9 Query
struct BI9Adapter : public BaseAdapter<BI9Adapter>
{
    using Param = BI9::Param;
    using Runtime = BI9::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI9::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI9::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI9::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI9::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI9::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI10 Query
struct BI10Adapter : public BaseAdapter<BI10Adapter>
{
    using Param = BI10::Param;
    using Runtime = BI10::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI10::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI10::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI10::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI10::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI10::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI11 Query
struct BI11Adapter : public BaseAdapter<BI11Adapter>
{
    using Param = BI11::Param;
    using Runtime = BI11::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI11::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI11::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI11::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI11::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI11::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI12 Query
struct BI12Adapter : public BaseAdapter<BI12Adapter>
{
    using Param = BI12::Param;
    using Runtime = BI12::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI12::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI12::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI12::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI12::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI12::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI13 Query
struct BI13Adapter : public BaseAdapter<BI13Adapter>
{
    using Param = BI13::Param;
    using Runtime = BI13::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI13::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI13::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI13::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI13::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI13::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI14 Query
struct BI14Adapter : public BaseAdapter<BI14Adapter>
{
    using Param = BI14::Param;
    using Runtime = BI14::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI14::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI14::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI14::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI14::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI14::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI15 Query
struct BI15Adapter : public BaseAdapter<BI15Adapter>
{
    using Param = BI15::Param;
    using Runtime = BI15::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI15::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI15::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI15::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI15::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI15::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI16 Query
struct BI16Adapter : public BaseAdapter<BI16Adapter>
{
    using Param = BI16::Param;
    using Runtime = BI16::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI16::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI16::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI16::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI16::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI16::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI17 Query
struct BI17Adapter : public BaseAdapter<BI17Adapter>
{
    using Param = BI17::Param;
    using Runtime = BI17::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI17::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI17::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI17::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI17::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI17::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI18 Query
struct BI18Adapter : public BaseAdapter<BI18Adapter>
{
    using Param = BI18::Param;
    using Runtime = BI18::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI18::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI18::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI18::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI18::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI18::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }
};

// BI19 Query
struct BI19Adapter : public BaseAdapter<BI19Adapter>
{
    using Param = BI19::Param;
    using Runtime = BI19::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI19::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI19::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI19::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI19::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI19::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }

    static void precompute_auto(BI::Graph &graph)
    {
        BI19::precompute(graph);
    }
};

// BI20 Query
struct BI20Adapter : public BaseAdapter<BI20Adapter>
{
    using Param = BI20::Param;
    using Runtime = BI20::Runtime;

    static bool readParams(std::string sf, std::vector<Param> &params, const std::string &a_b)
    {
        return BI20::readParams(sf, params, a_b);
    }

    static double auto_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        return BI20::hybrid_exec(cfg, scheduler, graph, params);
    }

    static void init_runtime(const Config &cfg, BI::Graph &graph, Runtime &runtime) { BI20::initRuntime(cfg, graph, runtime); }
    static void release_runtime(Runtime &runtime) { BI20::releaseRuntime(runtime); }
    static double auto_exec_with_runtime(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        return BI20::hybrid_exec(cfg, scheduler, graph, params, runtime);
    }

    static void precompute_auto(BI::Graph &graph)
    {
        BI20::precompute(graph);
    }
};

// Benchmark Runner
template <typename QueryModule>
void executeQueryWithParams(BI::Graph &graph,
                            const Config &cfg,
                            const std::string &bi_tag,
                            const std::string &a_b,
                            std::vector<typename QueryModule::Param> params,
                            bool record_summary = true,
                            bool run_precompute = true,
                            GLAP::Service::QueryRunMetrics *service_metrics = nullptr,
                            GLAP::Execution::QueryRuntimeState<QueryModule> *runtime_state = nullptr)
{
    namespace Output = GLAP::Output;
    uint32_t num = static_cast<uint32_t>(params.size());

    Output::fs::path output_dir;
    if (!cfg.inline_output || record_summary || cfg.placement_summary)
    {
        output_dir = Output::build_output_dir(cfg);
    }
    std::string file_prefix = bi_tag + a_b;
    std::optional<Output::SummaryWriter> summary_writer;
    if (record_summary)
    {
        summary_writer.emplace(cfg, bi_tag, a_b, output_dir, num);
    }
    std::optional<Output::PlacementSummaryWriter> placement_summary_writer;
    if (cfg.placement_summary)
    {
        placement_summary_writer.emplace(cfg, bi_tag, a_b, output_dir);
    }
    const bool collect_placement_summary = placement_summary_writer.has_value();

    auto make_output_file = [&](const std::string &mode)
    {
        if (summary_writer.has_value())
        {
            return summary_writer->make_result_path(mode);
        }
        std::string filename = file_prefix + "_" + Output::toLower(mode) + ".result";
        return (output_dir / filename).string();
    };

    auto append_summary = [&](const std::string &mode, double total_time_s, std::optional<double> cuda_ms = std::nullopt)
    {
        if (summary_writer.has_value())
        {
            summary_writer->append(mode, total_time_s, cuda_ms);
        }
    };
    auto append_placement_summary = [&](const std::string &mode, const GLAP::Hybrid::PlacementSummary &summary)
    {
        if (placement_summary_writer.has_value())
        {
            placement_summary_writer->append(mode, summary);
        }
    };

    GLAP::Execution::QueryRuntimeState<QueryModule> local_runtime_state;
    GLAP::Execution::QueryRuntimeState<QueryModule> &active_runtime_state =
        runtime_state == nullptr ? local_runtime_state : *runtime_state;
    const bool owns_runtime = runtime_state == nullptr;
    if (!active_runtime_state.initialized)
    {
        active_runtime_state.scheduler.recordFreeGPUMemory();
        QueryModule::init_runtime(cfg, graph, active_runtime_state.runtime);
        active_runtime_state.initialized = true;
    }
    auto &scheduler = active_runtime_state.scheduler;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Query Precomputation
    bool precompute = false;
    std::vector<std::string> precomputions = {"BI4", "BI6", "BI19", "BI20"};
    if (std::find(precomputions.begin(), precomputions.end(), bi_tag) != precomputions.end())
    {
        precompute = true;
    }

    // CPU-based Query
    if (cfg.cpu)
    {
        scheduler.setStrategy(GLAP::Hybrid::Scheduler::CPU_ONLY);
        std::string cpu_output_file = make_output_file("cpu");
        if (!cfg.inline_output && freopen(cpu_output_file.c_str(), "w", stdout) == nullptr)
        {
            perror("Failed to redirect stdout to CPU output file");
            exit(1);
        }

        print_header("CPU", bi_tag);
        if (precompute && run_precompute)
        {
            /* precomputaion */
            double time_start = timestamp();
            QueryModule::precompute_auto(graph);
            double time_end = timestamp();
            double time_pre = time_end - time_start;
            printf("Precomputation time: %.6f s\n", time_pre);
            if (service_metrics != nullptr)
            {
                service_metrics->precomputation_s = time_pre;
            }
        }
        /* query */
        double time_cpu_1 = timestamp();
        GLAP::Hybrid::PlacementSummary placement_summary;
        if (collect_placement_summary)
        {
            scheduler.setPlacementSummary(&placement_summary);
        }

        QueryModule::auto_exec_with_runtime(cfg, scheduler, graph, params, active_runtime_state.runtime);
        if (collect_placement_summary)
        {
            scheduler.setPlacementSummary(nullptr);
        }

        double time_cpu_2 = timestamp();
        double cpu_total_time = (time_cpu_2 - time_cpu_1);
        print_avg_time("CPU", bi_tag, cpu_total_time, num);
        append_summary("CPU", cpu_total_time);
        append_placement_summary("CPU", placement_summary);
        if (service_metrics != nullptr)
        {
            service_metrics->mode = "CPU";
            service_metrics->engine_time_s = cpu_total_time;
        }
    }

    // GPU-based Query
    if (cfg.gpu)
    {
        scheduler.setStrategy(GLAP::Hybrid::Scheduler::GPU_ONLY);
        std::string gpu_output_file = make_output_file("gpu");
        if (!cfg.inline_output && freopen(gpu_output_file.c_str(), "w", stdout) == nullptr)
        {
            perror("Failed to redirect stdout to GPU output file");
            exit(1);
        }

        print_header("GPU", bi_tag);
        if (precompute && run_precompute)
        {
            /* precomputaion */
            double time_start = timestamp();
            QueryModule::precompute_auto(graph);
            double time_end = timestamp();
            double time_pre = time_end - time_start;
            printf("Precomputation time: %.6f s\n", time_pre);
            if (service_metrics != nullptr)
            {
                service_metrics->precomputation_s = time_pre;
            }
        }
        /* query */
        double time_gpu_1 = timestamp();
        float cuda_time = 0;
        GLAP::Hybrid::PlacementSummary placement_summary;
        if (collect_placement_summary)
        {
            scheduler.setPlacementSummary(&placement_summary);
        }
        cudaEventRecord(start, 0);

        QueryModule::auto_exec_with_runtime(cfg, scheduler, graph, params, active_runtime_state.runtime);
        if (collect_placement_summary)
        {
            scheduler.setPlacementSummary(nullptr);
        }

        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        double time_gpu_2 = timestamp();
        cudaEventElapsedTime(&cuda_time, start, stop);
        print_avg_cuda_time("GPU", bi_tag, cuda_time, num);
        double gpu_total_time = (time_gpu_2 - time_gpu_1);
        print_avg_time("GPU", bi_tag, gpu_total_time, num);
        append_summary("GPU", gpu_total_time, static_cast<double>(cuda_time));
        append_placement_summary("GPU", placement_summary);
        if (service_metrics != nullptr)
        {
            service_metrics->mode = "GPU";
            service_metrics->engine_time_s = gpu_total_time;
            service_metrics->cuda_total_ms = static_cast<double>(cuda_time);
        }
    }

    // Auto mode
    if (cfg.auto_mode)
    {
        scheduler.setStrategy(GLAP::Hybrid::Scheduler::AUTO);
        std::string auto_output_file = make_output_file("auto");
        if (!cfg.inline_output && freopen(auto_output_file.c_str(), "w", stdout) == nullptr)
        {
            perror("Failed to redirect stdout to Auto output file");
            exit(1);
        }

        print_header("AUTO", bi_tag);
        if (precompute && run_precompute)
        {
            /* precomputaion */
            double time_start = timestamp();
            QueryModule::precompute_auto(graph);
            double time_end = timestamp();
            double time_pre = time_end - time_start;
            printf("Precomputation time: %.6f s\n", time_pre);
            if (service_metrics != nullptr)
            {
                service_metrics->precomputation_s = time_pre;
            }
        }
        /* query */
        double time_auto_1 = timestamp();
        float cuda_time = 0;
        GLAP::Hybrid::PlacementSummary placement_summary;
        if (collect_placement_summary)
        {
            scheduler.setPlacementSummary(&placement_summary);
        }
        cudaEventRecord(start, 0);

        QueryModule::auto_exec_with_runtime(cfg, scheduler, graph, params, active_runtime_state.runtime);
        if (collect_placement_summary)
        {
            scheduler.setPlacementSummary(nullptr);
        }

        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        double time_auto_2 = timestamp();
        cudaEventElapsedTime(&cuda_time, start, stop);
        print_avg_cuda_time("AUTO", bi_tag, cuda_time, num);
        double auto_total_time = (time_auto_2 - time_auto_1);
        print_avg_time("AUTO", bi_tag, auto_total_time, num);
        append_summary("AUTO", auto_total_time, static_cast<double>(cuda_time));
        append_placement_summary("AUTO", placement_summary);
        if (service_metrics != nullptr)
        {
            service_metrics->mode = "AUTO";
            service_metrics->engine_time_s = auto_total_time;
            service_metrics->cuda_total_ms = static_cast<double>(cuda_time);
        }
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    if (owns_runtime && active_runtime_state.initialized)
    {
        QueryModule::release_runtime(active_runtime_state.runtime);
        active_runtime_state.scheduler.clearRecordedFreeGPUMemory();
        active_runtime_state.initialized = false;
    }
}

template <typename QueryModule>
void query(BI::Graph &graph,
           const Config &cfg,
           const std::string &bi_tag, const std::string &a_b,
           bool record_summary = true)
{
    std::vector<typename QueryModule::Param> params;
    const double param_prepare_start = timestamp();
    if (!QueryModule::readParams(cfg.sf, params, a_b))
        return;
    const double param_prepare_end = timestamp();

    if (cfg.param_index >= 0)
    {
        const std::size_t selected_index = static_cast<std::size_t>(cfg.param_index);
        if (selected_index >= params.size())
        {
            std::cerr << "Invalid param_index " << cfg.param_index
                      << " for query " << bi_tag << a_b
                      << " with " << params.size() << " parameters" << std::endl;
            return;
        }

        params = {params[selected_index]};
    }

    GLAP::Service::QueryRunMetrics metrics;
    metrics.param_prepare_s = param_prepare_end - param_prepare_start;
    executeQueryWithParams<QueryModule>(graph, cfg, bi_tag, a_b, params, record_summary, true, &metrics);
}

#endif // QUERY_H
