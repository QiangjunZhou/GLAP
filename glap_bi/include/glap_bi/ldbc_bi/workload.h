#pragma once

#include "glap_bi/ldbc_bi/query.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <thread>

#ifdef ENABLE_CUDA_PROFILER
#include <cuda_profiler_api.h>
#define CUDA_PROFILER_START() cudaProfilerStart()
#define CUDA_PROFILER_STOP() cudaProfilerStop()
#else
#define CUDA_PROFILER_START() ((void)0)
#define CUDA_PROFILER_STOP() ((void)0)
#endif

namespace GLAP
{

    namespace LdbcBi
    {
        inline bool loadGraph(const Config &cfg, BI::Graph &graph)
        {
            if (!BI::loadGraphWithTime(cfg.sf, graph))
            {
                std::fprintf(stderr, "Failed to load graph (sf=%s)\n", cfg.sf.c_str());
                return false;
            }
            graph.writeRangeMemoryReport(cfg.output_dir);
            return true;
        }

        inline void processQuery(const Config &cfg, BI::Graph &graph, bool record_summary = true)
        {
            activateConfig(cfg);

            if (cfg.query_variant == "1")
            {
                query<BI1Adapter>(graph, cfg, "BI1", "", record_summary);
            }
            else if (cfg.query_variant == "2a")
            {
                query<BI2Adapter>(graph, cfg, "BI2", "a", record_summary);
            }
            else if (cfg.query_variant == "2b")
            {
                query<BI2Adapter>(graph, cfg, "BI2", "b", record_summary);
            }
            else if (cfg.query_variant == "3")
            {
                query<BI3Adapter>(graph, cfg, "BI3", "", record_summary);
            }
            else if (cfg.query_variant == "4")
            {
                query<BI4Adapter>(graph, cfg, "BI4", "", record_summary);
            }
            else if (cfg.query_variant == "5")
            {
                query<BI5Adapter>(graph, cfg, "BI5", "", record_summary);
            }
            else if (cfg.query_variant == "6")
            {
                query<BI6Adapter>(graph, cfg, "BI6", "", record_summary);
            }
            else if (cfg.query_variant == "7")
            {
                query<BI7Adapter>(graph, cfg, "BI7", "", record_summary);
            }
            else if (cfg.query_variant == "8a")
            {
                query<BI8Adapter>(graph, cfg, "BI8", "a", record_summary);
            }
            else if (cfg.query_variant == "8b")
            {
                query<BI8Adapter>(graph, cfg, "BI8", "b", record_summary);
            }
            else if (cfg.query_variant == "9")
            {
                query<BI9Adapter>(graph, cfg, "BI9", "", record_summary);
            }
            else if (cfg.query_variant == "10a")
            {
                query<BI10Adapter>(graph, cfg, "BI10", "a", record_summary);
            }
            else if (cfg.query_variant == "10b")
            {
                query<BI10Adapter>(graph, cfg, "BI10", "b", record_summary);
            }
            else if (cfg.query_variant == "11")
            {
                query<BI11Adapter>(graph, cfg, "BI11", "", record_summary);
            }
            else if (cfg.query_variant == "12")
            {
                query<BI12Adapter>(graph, cfg, "BI12", "", record_summary);
            }
            else if (cfg.query_variant == "13")
            {
                query<BI13Adapter>(graph, cfg, "BI13", "", record_summary);
            }
            else if (cfg.query_variant == "14a")
            {
                query<BI14Adapter>(graph, cfg, "BI14", "a", record_summary);
            }
            else if (cfg.query_variant == "14b")
            {
                query<BI14Adapter>(graph, cfg, "BI14", "b", record_summary);
            }
            else if (cfg.query_variant == "15a")
            {
                query<BI15Adapter>(graph, cfg, "BI15", "a", record_summary);
            }
            else if (cfg.query_variant == "15b")
            {
                query<BI15Adapter>(graph, cfg, "BI15", "b", record_summary);
            }
            else if (cfg.query_variant == "16a")
            {
                query<BI16Adapter>(graph, cfg, "BI16", "a", record_summary);
            }
            else if (cfg.query_variant == "16b")
            {
                query<BI16Adapter>(graph, cfg, "BI16", "b", record_summary);
            }
            else if (cfg.query_variant == "17")
            {
                query<BI17Adapter>(graph, cfg, "BI17", "", record_summary);
            }
            else if (cfg.query_variant == "18")
            {
                query<BI18Adapter>(graph, cfg, "BI18", "", record_summary);
            }
            else if (cfg.query_variant == "19a")
            {
                query<BI19Adapter>(graph, cfg, "BI19", "a", record_summary);
            }
            else if (cfg.query_variant == "19b")
            {
                query<BI19Adapter>(graph, cfg, "BI19", "b", record_summary);
            }
            else if (cfg.query_variant == "20a")
            {
                query<BI20Adapter>(graph, cfg, "BI20", "a", record_summary);
            }
            else if (cfg.query_variant == "20b")
            {
                query<BI20Adapter>(graph, cfg, "BI20", "b", record_summary);
            }
            else
            {
                std::printf("Invalid query variant: %s\n", cfg.query_variant.c_str());
            }
        }

        inline void warmupQuery(const Config &cfg, BI::Graph &graph)
        {
            Config saved_cfg = ::cfg;
            Config warmup_cfg = cfg;
            warmup_cfg.num_params = 3;
            processQuery(warmup_cfg, graph, false);
            activateConfig(saved_cfg);
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }

        inline const std::vector<std::string> &allQueryVariants()
        {
            static const std::vector<std::string> variants = {
                "1", "2a", "2b", "3", "4", "5", "6", "7", "8a", "8b", "9",
                "10a", "10b", "11", "12", "13", "14a", "14b", "15a", "15b",
                "16a", "16b", "17", "18", "19a", "19b", "20a", "20b"};
            return variants;
        }

        inline const std::vector<std::string> &caseStudyQueryVariants()
        {
            static const std::vector<std::string> variants = {"11", "18"};
            return variants;
        }

    } // namespace LdbcBi

} // namespace GLAP
