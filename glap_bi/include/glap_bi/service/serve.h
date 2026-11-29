#pragma once

#include <algorithm>
#include <any>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <unistd.h>
#include <vector>

#ifdef ENABLE_CUDA_PROFILER
#include <cuda_profiler_api.h>
#endif

namespace GLAP
{
namespace Service
{
    inline void startCudaProfiler()
    {
#ifdef ENABLE_CUDA_PROFILER
        cudaProfilerStart();
#endif
    }

    inline void stopCudaProfiler()
    {
#ifdef ENABLE_CUDA_PROFILER
        cudaProfilerStop();
#endif
    }

    struct ServeCommand
    {
        std::string name;
        std::unordered_map<std::string, std::string> args;
    };

    struct CachedQueryEntry
    {
        std::any params;
    };

    struct CachedRuntimeEntry
    {
        std::any runtime_state;
        bool precomputed{false};
        std::function<void(std::any &)> cleanup;
    };

    inline std::string toUpper(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c)
                       { return static_cast<char>(std::toupper(c)); });
        return value;
    }

    inline bool parseBoolValue(const std::string &value)
    {
        if (value == "1" || value == "true" || value == "TRUE" || value == "yes")
        {
            return true;
        }
        if (value == "0" || value == "false" || value == "FALSE" || value == "no")
        {
            return false;
        }
        throw std::runtime_error("Invalid boolean value: " + value);
    }

    inline ServeCommand parseServeCommand(const std::string &line)
    {
        ServeCommand command;
        std::stringstream ss(line);
        std::string token;

        if (!std::getline(ss, command.name, '\t') || command.name.empty())
        {
            throw std::runtime_error("Empty service command");
        }

        while (std::getline(ss, token, '\t'))
        {
            const std::size_t pos = token.find('=');
            if (pos == std::string::npos)
            {
                throw std::runtime_error("Malformed command token: " + token);
            }
            command.args[token.substr(0, pos)] = token.substr(pos + 1);
        }

        return command;
    }

    inline std::string jsonEscape(const std::string &value)
    {
        std::string escaped;
        escaped.reserve(value.size());

        for (unsigned char c : value)
        {
            switch (c)
            {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\b':
                escaped += "\\b";
                break;
            case '\f':
                escaped += "\\f";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                if (c < 0x20)
                {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    escaped += buffer;
                }
                else
                {
                    escaped.push_back(static_cast<char>(c));
                }
            }
        }

        return escaped;
    }

    inline void writeProtocolLine(int protocol_fd, const std::string &line)
    {
        const std::string payload = line + "\n";
        const char *buffer = payload.c_str();
        std::size_t remaining = payload.size();

        while (remaining > 0)
        {
            const ssize_t written = ::write(protocol_fd, buffer, remaining);
            if (written <= 0)
            {
                throw std::runtime_error("Failed to write service response");
            }
            buffer += written;
            remaining -= static_cast<std::size_t>(written);
        }
    }

    inline std::string captureStdout(const std::function<void()> &fn, double *capture_time_s = nullptr)
    {
        const auto capture_start = std::chrono::steady_clock::now();
        std::fflush(stdout);
        const int saved_stdout = ::dup(STDOUT_FILENO);
        if (saved_stdout < 0)
        {
            throw std::runtime_error("Failed to duplicate stdout");
        }

        int pipefd[2];
        if (::pipe(pipefd) != 0)
        {
            ::close(saved_stdout);
            throw std::runtime_error("Failed to create capture pipe");
        }

        if (::dup2(pipefd[1], STDOUT_FILENO) < 0)
        {
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            ::close(saved_stdout);
            throw std::runtime_error("Failed to redirect stdout to capture pipe");
        }

        try
        {
            fn();
            std::fflush(stdout);
        }
        catch (...)
        {
            ::dup2(saved_stdout, STDOUT_FILENO);
            ::close(saved_stdout);
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            throw;
        }

        if (::dup2(saved_stdout, STDOUT_FILENO) < 0)
        {
            ::close(saved_stdout);
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            throw std::runtime_error("Failed to restore stdout");
        }
        ::close(saved_stdout);
        ::close(pipefd[1]);

        std::string output;
        char buffer[4096];
        while (true)
        {
            const ssize_t bytes_read = ::read(pipefd[0], buffer, sizeof(buffer));
            if (bytes_read < 0)
            {
                ::close(pipefd[0]);
                throw std::runtime_error("Failed to read capture pipe");
            }
            if (bytes_read == 0)
            {
                break;
            }
            output.append(buffer, static_cast<std::size_t>(bytes_read));
        }
        ::close(pipefd[0]);

        if (capture_time_s != nullptr)
        {
            const auto capture_end = std::chrono::steady_clock::now();
            *capture_time_s = std::chrono::duration<double>(capture_end - capture_start).count();
        }
        return output;
    }

    inline std::string requireArg(const std::unordered_map<std::string, std::string> &args, const std::string &key)
    {
        const auto it = args.find(key);
        if (it == args.end())
        {
            throw std::runtime_error("Missing required service argument: " + key);
        }
        return it->second;
    }

    inline int parseIntArg(const std::unordered_map<std::string, std::string> &args, const std::string &key, int default_value)
    {
        const auto it = args.find(key);
        return it == args.end() ? default_value : std::stoi(it->second);
    }

    inline void configureMode(Config &cfg, const std::string &mode)
    {
        cfg.cpu = false;
        cfg.gpu = false;
        cfg.auto_mode = false;

        if (mode == "cpu")
        {
            cfg.cpu = true;
        }
        else if (mode == "gpu")
        {
            cfg.gpu = true;
        }
        else if (mode == "both")
        {
            cfg.cpu = true;
            cfg.gpu = true;
        }
        else if (mode == "auto")
        {
            cfg.auto_mode = true;
        }
        else if (mode == "all")
        {
            cfg.cpu = true;
            cfg.gpu = true;
            cfg.auto_mode = true;
        }
        else
        {
            throw std::runtime_error("Unsupported execution mode: " + mode);
        }
    }

    inline void applyRequestOverrides(const std::unordered_map<std::string, std::string> &args, Config &cfg)
    {
        auto applyBool = [&](const char *key, bool &target)
        {
            const auto it = args.find(key);
            if (it != args.end())
            {
                target = parseBoolValue(it->second);
            }
        };
        auto applySize = [&](const char *key, std::size_t &target)
        {
            const auto it = args.find(key);
            if (it != args.end())
            {
                target = static_cast<std::size_t>(std::stoull(it->second));
            }
        };
        auto applyInt = [&](const char *key, int &target)
        {
            const auto it = args.find(key);
            if (it != args.end())
            {
                target = std::stoi(it->second);
            }
        };
        auto applyPositiveDouble = [&](const char *key, double &target)
        {
            const auto it = args.find(key);
            if (it == args.end())
            {
                return;
            }

            const double value = std::stod(it->second);
            if (!std::isfinite(value) || value <= 0.0)
            {
                throw std::runtime_error(std::string("Invalid positive numeric value for ") + key + ": " + it->second);
            }
            target = value;
        };

        applyBool("cpu_parallel", cfg.cpu_parallel);
        applyBool("dynamic_threads", cfg.dynamic_threads);
        applyInt("num_threads", cfg.num_threads);
        applyBool("range_view", cfg.range_view);
        applyBool("gpu_streams", cfg.gpu_streams);
        applyInt("num_streams", cfg.num_streams);
        applyBool("pool_optimization", cfg.pool_optimization);
        applySize("threshold_projection", cfg.threshold_projection);
        applySize("threshold_filter", cfg.threshold_filter);
        applySize("threshold_groupby", cfg.threshold_groupby);
        applySize("threshold_aggregate", cfg.threshold_aggregate);
        applySize("threshold_topk", cfg.threshold_topk);
        applySize("threshold_traversal", cfg.threshold_traversal);
        applySize("chunk_size", cfg.parallel_chunk_size);
        applySize("stream_chunk_size", cfg.stream_chunk_size);
        applyPositiveDouble("traversal_r_case1_gpu", cfg.traversal_r_case1_gpu);
        applyPositiveDouble("traversal_alpha", cfg.traversal_alpha);
        applyBool("placement_summary", cfg.placement_summary);

        const auto output_dir = args.find("output_dir");
        if (output_dir != args.end())
        {
            cfg.output_dir = output_dir->second;
        }

        const auto summary_dir = args.find("summary_dir");
        if (summary_dir != args.end())
        {
            cfg.summary_dir = summary_dir->second;
        }

        const auto summary_file = args.find("summary_file");
        if (summary_file != args.end())
        {
            cfg.summary_file = summary_file->second;
        }

        const auto run_label = args.find("run_label");
        if (run_label != args.end())
        {
            cfg.run_label = run_label->second;
        }

        applyRuntimeConfig(cfg);
    }

    inline bool queryNeedsPrecompute(const std::string &bi_tag)
    {
        static const std::unordered_set<std::string> precompute_queries = {"BI4", "BI6", "BI19", "BI20"};
        return precompute_queries.find(bi_tag) != precompute_queries.end();
    }

    inline std::string buildRuntimeConfigSignature(const Config &cfg)
    {
        std::ostringstream os;
        os << "cpu=" << cfg.cpu
           << "|gpu=" << cfg.gpu
           << "|auto=" << cfg.auto_mode
           << "|cpu_parallel=" << cfg.cpu_parallel
           << "|dynamic_threads=" << cfg.dynamic_threads
           << "|num_threads=" << cfg.num_threads
           << "|range_view=" << cfg.range_view
           << "|gpu_streams=" << cfg.gpu_streams
           << "|num_streams=" << cfg.num_streams
           << "|pool_optimization=" << cfg.pool_optimization
           << "|threshold_projection=" << cfg.threshold_projection
           << "|threshold_filter=" << cfg.threshold_filter
           << "|threshold_groupby=" << cfg.threshold_groupby
           << "|threshold_aggregate=" << cfg.threshold_aggregate
           << "|threshold_topk=" << cfg.threshold_topk
           << "|threshold_traversal=" << cfg.threshold_traversal
           << "|traversal_r_case1_gpu=" << cfg.traversal_r_case1_gpu
           << "|traversal_alpha=" << cfg.traversal_alpha
           << "|parallel_chunk_size=" << cfg.parallel_chunk_size
           << "|stream_chunk_size=" << cfg.stream_chunk_size;
        return os.str();
    }

    inline void cleanupRuntimeEntry(CachedRuntimeEntry &entry)
    {
        if (entry.cleanup && entry.runtime_state.has_value())
        {
            entry.cleanup(entry.runtime_state);
        }
        entry.runtime_state.reset();
        entry.precomputed = false;
    }

    inline void evictOtherRuntimes(std::unordered_map<std::string, CachedRuntimeEntry> &runtime_cache,
                                   const std::string &keep_key)
    {
        for (auto it = runtime_cache.begin(); it != runtime_cache.end();)
        {
            if (it->first == keep_key)
            {
                ++it;
                continue;
            }

            cleanupRuntimeEntry(it->second);
            it = runtime_cache.erase(it);
        }
    }

    template <typename Adapter>
    inline CachedQueryEntry &loadCachedParams(std::unordered_map<std::string, CachedQueryEntry> &cache,
                                              const std::string &cache_key,
                                              const std::string &sf,
                                              const std::string &a_b,
                                              GLAP::Service::QueryRunMetrics &metrics)
    {
        auto &entry = cache[cache_key];
        if (!entry.params.has_value())
        {
            using ParamVector = std::vector<typename Adapter::Param>;
            ParamVector params;
            const double start = timestamp();
            if (!Adapter::readParams(sf, params, a_b))
            {
                throw std::runtime_error("Failed to load parameters for " + cache_key);
            }
            metrics.param_prepare_s = timestamp() - start;
            entry.params = std::move(params);
        }
        return entry;
    }

    template <typename Adapter>
    inline GLAP::Execution::QueryRuntimeState<Adapter> &loadCachedRuntime(
        std::unordered_map<std::string, CachedRuntimeEntry> &runtime_cache,
        const std::string &runtime_key,
        const Config &cfg,
        BI::Graph &graph)
    {
        using RuntimeState = GLAP::Execution::QueryRuntimeState<Adapter>;

        auto &entry = runtime_cache[runtime_key];
        if (!entry.runtime_state.has_value())
        {
            entry.runtime_state = std::make_shared<RuntimeState>();
            entry.cleanup = [](std::any &value)
            {
                auto state = std::any_cast<std::shared_ptr<RuntimeState>>(value);
                if (!state || !state->initialized)
                {
                    return;
                }
                Adapter::release_runtime(state->runtime);
                state->scheduler.clearRecordedFreeGPUMemory();
                state->initialized = false;
            };
        }

        auto runtime_state_ptr = std::any_cast<std::shared_ptr<RuntimeState>>(entry.runtime_state);
        auto &runtime_state = *runtime_state_ptr;
        if (!runtime_state.initialized)
        {
            runtime_state.scheduler.recordFreeGPUMemory();
            Adapter::init_runtime(cfg, graph, runtime_state.runtime);
            runtime_state.initialized = true;
        }

        return runtime_state;
    }

    template <typename Adapter>
    inline std::string executeCachedQuery(BI::Graph &graph,
                                          const Config &request_cfg,
                                          const std::string &bi_tag,
                                          const std::string &a_b,
                                          bool warmup_only,
                                          std::unordered_map<std::string, CachedQueryEntry> &param_cache,
                                          std::unordered_map<std::string, CachedRuntimeEntry> &runtime_cache,
                                          GLAP::Service::QueryRunMetrics &metrics)
    {
        using Param = typename Adapter::Param;
        using ParamVector = std::vector<Param>;

        const std::string param_cache_key = request_cfg.sf + ":" + request_cfg.query_variant;
        CachedQueryEntry &param_entry = loadCachedParams<Adapter>(param_cache, param_cache_key, request_cfg.sf, a_b, metrics);
        auto &cached_params = std::any_cast<ParamVector &>(param_entry.params);
        if (cached_params.empty())
        {
            throw std::runtime_error("No parameters loaded for query " + request_cfg.query_variant);
        }

        ParamVector selected_params;
        if (warmup_only)
        {
            const std::size_t warmup_count = std::min<std::size_t>(3, cached_params.size());
            selected_params.assign(cached_params.begin(), cached_params.begin() + warmup_count);
        }
        else
        {
            if (request_cfg.param_index < 0)
            {
                throw std::runtime_error("param_index is required for service RUN");
            }
            const std::size_t selected_index = static_cast<std::size_t>(request_cfg.param_index);
            if (selected_index >= cached_params.size())
            {
                throw std::runtime_error("Invalid param_index " + std::to_string(request_cfg.param_index) +
                                         " for query " + request_cfg.query_variant);
            }
            selected_params.push_back(cached_params[selected_index]);
        }

        Config exec_cfg = request_cfg;
        exec_cfg.param_index = warmup_only ? -1 : request_cfg.param_index;
        exec_cfg.num_params = static_cast<uint32_t>(selected_params.size());
        exec_cfg.inline_output = true;

        const std::string runtime_key =
            request_cfg.sf + ":" + bi_tag + ":" + buildRuntimeConfigSignature(exec_cfg);
        // keep only the active query-family runtime/config alive in the worker
        evictOtherRuntimes(runtime_cache, runtime_key);
        auto &runtime_entry = runtime_cache[runtime_key];
        auto &runtime_state = loadCachedRuntime<Adapter>(runtime_cache, runtime_key, exec_cfg, graph);
        const bool run_precompute = queryNeedsPrecompute(bi_tag) && !runtime_entry.precomputed;
        const double service_start = timestamp();
        double capture_time_s = 0.0;
        const std::string payload = captureStdout(
            [&]()
            {
                executeQueryWithParams<Adapter>(
                    graph,
                    exec_cfg,
                    bi_tag,
                    a_b,
                    selected_params,
                    false,
                    run_precompute,
                    &metrics,
                    &runtime_state);
            },
            &capture_time_s);
        if (run_precompute)
        {
            runtime_entry.precomputed = true;
        }
        metrics.result_serialize_s = std::max(0.0, capture_time_s - metrics.engine_time_s - metrics.precomputation_s);
        metrics.service_total_s = std::max(0.0, timestamp() - service_start - metrics.precomputation_s);
        return payload;
    }

    inline std::string dispatchQuery(BI::Graph &graph,
                                     const Config &request_cfg,
                                     bool warmup_only,
                                     std::unordered_map<std::string, CachedQueryEntry> &param_cache,
                                     std::unordered_map<std::string, CachedRuntimeEntry> &runtime_cache,
                                     GLAP::Service::QueryRunMetrics &metrics)
    {
        if (request_cfg.query_variant == "1")
        {
            return executeCachedQuery<BI1Adapter>(graph, request_cfg, "BI1", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "2a")
        {
            return executeCachedQuery<BI2Adapter>(graph, request_cfg, "BI2", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "2b")
        {
            return executeCachedQuery<BI2Adapter>(graph, request_cfg, "BI2", "b", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "3")
        {
            return executeCachedQuery<BI3Adapter>(graph, request_cfg, "BI3", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "4")
        {
            return executeCachedQuery<BI4Adapter>(graph, request_cfg, "BI4", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "5")
        {
            return executeCachedQuery<BI5Adapter>(graph, request_cfg, "BI5", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "6")
        {
            return executeCachedQuery<BI6Adapter>(graph, request_cfg, "BI6", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "7")
        {
            return executeCachedQuery<BI7Adapter>(graph, request_cfg, "BI7", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "8a")
        {
            return executeCachedQuery<BI8Adapter>(graph, request_cfg, "BI8", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "8b")
        {
            return executeCachedQuery<BI8Adapter>(graph, request_cfg, "BI8", "b", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "9")
        {
            return executeCachedQuery<BI9Adapter>(graph, request_cfg, "BI9", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "10a")
        {
            return executeCachedQuery<BI10Adapter>(graph, request_cfg, "BI10", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "10b")
        {
            return executeCachedQuery<BI10Adapter>(graph, request_cfg, "BI10", "b", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "11")
        {
            return executeCachedQuery<BI11Adapter>(graph, request_cfg, "BI11", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "12")
        {
            return executeCachedQuery<BI12Adapter>(graph, request_cfg, "BI12", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "13")
        {
            return executeCachedQuery<BI13Adapter>(graph, request_cfg, "BI13", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "14a")
        {
            return executeCachedQuery<BI14Adapter>(graph, request_cfg, "BI14", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "14b")
        {
            return executeCachedQuery<BI14Adapter>(graph, request_cfg, "BI14", "b", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "15a")
        {
            return executeCachedQuery<BI15Adapter>(graph, request_cfg, "BI15", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "15b")
        {
            return executeCachedQuery<BI15Adapter>(graph, request_cfg, "BI15", "b", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "16a")
        {
            return executeCachedQuery<BI16Adapter>(graph, request_cfg, "BI16", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "16b")
        {
            return executeCachedQuery<BI16Adapter>(graph, request_cfg, "BI16", "b", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "17")
        {
            return executeCachedQuery<BI17Adapter>(graph, request_cfg, "BI17", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "18")
        {
            return executeCachedQuery<BI18Adapter>(graph, request_cfg, "BI18", "", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "19a")
        {
            return executeCachedQuery<BI19Adapter>(graph, request_cfg, "BI19", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "19b")
        {
            return executeCachedQuery<BI19Adapter>(graph, request_cfg, "BI19", "b", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "20a")
        {
            return executeCachedQuery<BI20Adapter>(graph, request_cfg, "BI20", "a", warmup_only, param_cache, runtime_cache, metrics);
        }
        if (request_cfg.query_variant == "20b")
        {
            return executeCachedQuery<BI20Adapter>(graph, request_cfg, "BI20", "b", warmup_only, param_cache, runtime_cache, metrics);
        }

        throw std::runtime_error("Invalid query variant: " + request_cfg.query_variant);
    }

    inline std::string buildWarmupResponse(const Config &request_cfg,
                                           const std::string &mode,
                                           const GLAP::Service::QueryRunMetrics &metrics)
    {
        std::ostringstream os;
        os << R"({"ok":true,"status":"warmed","query":")" << jsonEscape(request_cfg.query_variant)
           << R"(","sf":")" << jsonEscape(request_cfg.sf)
           << R"(","mode":")" << jsonEscape(toUpper(mode))
           << R"(","service_total_s":)" << metrics.service_total_s
           << R"(,"engine_time_s":)" << metrics.engine_time_s
           << R"(,"param_prepare_s":)" << metrics.param_prepare_s
           << R"(,"result_serialize_s":)" << metrics.result_serialize_s
           << R"(,"precomputation_time_s":)" << metrics.precomputation_s
           << "}";
        return os.str();
    }

    inline std::string buildRunResponse(const Config &request_cfg,
                                        const std::string &mode,
                                        const std::string &payload,
                                        const GLAP::Service::QueryRunMetrics &metrics)
    {
        std::ostringstream os;
        os << R"({"ok":true,"query":")" << jsonEscape(request_cfg.query_variant)
           << R"(","sf":")" << jsonEscape(request_cfg.sf)
           << R"(","param_index":)" << request_cfg.param_index
           << R"(,"payload":")" << jsonEscape(payload)
           << R"(","mode":")" << jsonEscape(toUpper(mode))
           << R"(","service_total_s":)" << metrics.service_total_s
           << R"(,"engine_time_s":)" << metrics.engine_time_s
           << R"(,"param_prepare_s":)" << metrics.param_prepare_s
           << R"(,"result_serialize_s":)" << metrics.result_serialize_s
           << R"(,"cuda_total_ms":)" << metrics.cuda_total_ms
           << R"(,"precomputation_time_s":)" << metrics.precomputation_s
           << "}";
        return os.str();
    }

    inline int runServeMode(int argc,
                            char **argv,
                            const std::function<bool(const Config &, BI::Graph &)> &loadGraph,
                            const std::function<void(const Config &, BI::Graph &, bool)> &processQuery,
                            const std::function<void(const Config &, BI::Graph &)> &warmupQuery)
    {
        Config base_cfg;
        setDefaultConfig(base_cfg, true, false, false);
        base_cfg.output_dir = "results/service";
        base_cfg.summary_dir.clear();
        base_cfg.summary_file.clear();
        base_cfg.run_label.clear();
        base_cfg.inline_output = true;
        base_cfg.num_params = 1;

        for (int i = 2; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--sf")
            {
                if (i + 1 >= argc)
                {
                    std::cerr << "--sf requires a value" << std::endl;
                    return -1;
                }
                base_cfg.sf = argv[++i];
            }
            else if (arg == "--output-dir")
            {
                if (i + 1 >= argc)
                {
                    std::cerr << "--output-dir requires a value" << std::endl;
                    return -1;
                }
                base_cfg.output_dir = argv[++i];
            }
            else
            {
                std::cerr << "Unsupported serve argument: " << arg << std::endl;
                return -1;
            }
        }

        BI::Graph graph;
        std::unordered_map<std::string, CachedQueryEntry> param_cache;
        std::unordered_map<std::string, CachedRuntimeEntry> runtime_cache;
        const int protocol_fd = ::dup(STDOUT_FILENO);
        if (protocol_fd < 0)
        {
            std::perror("Failed to duplicate stdout for service protocol");
            return -1;
        }

        std::fflush(stdout);
        if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
        {
            std::perror("Failed to redirect stdout to stderr for service logs");
            ::close(protocol_fd);
            return -1;
        }

        if (!loadGraph(base_cfg, graph))
        {
            ::close(protocol_fd);
            return -1;
        }

        std::string line;
        bool profiler_active = false;
        while (std::getline(std::cin, line))
        {
            if (line.empty())
            {
                continue;
            }

            try
            {
                const ServeCommand command = parseServeCommand(line);
                if (command.name == "EXIT")
                {
                    if (profiler_active)
                    {
                        stopCudaProfiler();
                        profiler_active = false;
                    }
                    writeProtocolLine(protocol_fd, R"({"ok":true,"status":"bye"})");
                    break;
                }

                if (command.name == "PROFILE_START")
                {
                    if (!profiler_active)
                    {
                        startCudaProfiler();
                        profiler_active = true;
                    }
                    writeProtocolLine(protocol_fd, R"({"ok":true,"status":"profile_started"})");
                    continue;
                }

                if (command.name == "PROFILE_STOP")
                {
                    if (profiler_active)
                    {
                        stopCudaProfiler();
                        profiler_active = false;
                    }
                    writeProtocolLine(protocol_fd, R"({"ok":true,"status":"profile_stopped"})");
                    continue;
                }

                Config request_cfg = base_cfg;
                request_cfg.query_variant = requireArg(command.args, "query");
                request_cfg.param_index = parseIntArg(command.args, "param_index", 0);
                request_cfg.inline_output = true;
                request_cfg.num_params = 1;
                configureMode(request_cfg, requireArg(command.args, "mode"));
                applyRequestOverrides(command.args, request_cfg);
                activateConfig(request_cfg);

                GLAP::Service::QueryRunMetrics metrics;
                if (command.name == "WARMUP")
                {
                    dispatchQuery(graph, request_cfg, true, param_cache, runtime_cache, metrics);
                    writeProtocolLine(protocol_fd, buildWarmupResponse(request_cfg, requireArg(command.args, "mode"), metrics));
                    continue;
                }

                if (command.name != "RUN")
                {
                    throw std::runtime_error("Unsupported service command: " + command.name);
                }

                const std::string payload = dispatchQuery(graph, request_cfg, false, param_cache, runtime_cache, metrics);
                writeProtocolLine(protocol_fd, buildRunResponse(request_cfg, requireArg(command.args, "mode"), payload, metrics));
            }
            catch (const std::exception &e)
            {
                if (profiler_active)
                {
                    stopCudaProfiler();
                    profiler_active = false;
                }
                const std::string response =
                    std::string(R"({"ok":false,"error":")") + jsonEscape(e.what()) + R"("})";
                writeProtocolLine(protocol_fd, response);
            }
        }

        for (auto &[_, entry] : runtime_cache)
        {
            if (entry.cleanup && entry.runtime_state.has_value())
            {
                entry.cleanup(entry.runtime_state);
            }
        }

        ::close(protocol_fd);
        return 0;
    }
} // namespace Service
} // namespace GLAP
