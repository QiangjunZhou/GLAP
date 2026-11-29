#pragma once

#include <chrono>
#include <cstdint>
#include <utility>

namespace BI
{

    enum class LoadMode : uint8_t
    {
        WithRange,
        WithoutRange
    };

    enum class GraphLoadPhase : uint8_t
    {
        CsvParse,
        RangeBuild
    };

    enum class CsvHeaderMode : uint8_t
    {
        Auto,
        SkipFirstLine,
        KeepFirstLine
    };

    struct GraphLoadMetrics
    {
        double csv_parse_s = 0.0;
        double range_build_s = 0.0;
        double other_ingestion_s = 0.0;
        double total_s = 0.0;
        uint64_t vertex_count = 0;
        uint64_t edge_count = 0;
    };

    struct GraphLoadContext
    {
        LoadMode mode = LoadMode::WithRange;
        GraphLoadMetrics *metrics = nullptr;
        CsvHeaderMode csv_header_mode = CsvHeaderMode::Auto;
    };

    inline thread_local GraphLoadContext *active_graph_load_context = nullptr;

    inline LoadMode activeLoadMode()
    {
        return active_graph_load_context == nullptr
                   ? LoadMode::WithRange
                   : active_graph_load_context->mode;
    }

    inline CsvHeaderMode activeCsvHeaderMode()
    {
        return active_graph_load_context == nullptr
                   ? CsvHeaderMode::Auto
                   : active_graph_load_context->csv_header_mode;
    }

    class ScopedGraphLoadContext
    {
    public:
        explicit ScopedGraphLoadContext(GraphLoadContext &context)
            : previous_(active_graph_load_context)
        {
            active_graph_load_context = &context;
        }

        ~ScopedGraphLoadContext()
        {
            active_graph_load_context = previous_;
        }

        ScopedGraphLoadContext(const ScopedGraphLoadContext &) = delete;
        ScopedGraphLoadContext &operator=(const ScopedGraphLoadContext &) = delete;

    private:
        GraphLoadContext *previous_;
    };

    class ScopedGraphLoadPhase
    {
    public:
        explicit ScopedGraphLoadPhase(const GraphLoadPhase phase)
            : phase_(phase), enabled_(active_graph_load_context != nullptr && active_graph_load_context->metrics != nullptr)
        {
            if (enabled_)
            {
                start_ = Clock::now();
            }
        }

        ~ScopedGraphLoadPhase()
        {
            if (!enabled_)
            {
                return;
            }

            const double elapsed_s = std::chrono::duration<double>(Clock::now() - start_).count();
            auto &metrics = *active_graph_load_context->metrics;
            if (phase_ == GraphLoadPhase::CsvParse)
            {
                metrics.csv_parse_s += elapsed_s;
            }
            else
            {
                metrics.range_build_s += elapsed_s;
            }
        }

        ScopedGraphLoadPhase(const ScopedGraphLoadPhase &) = delete;
        ScopedGraphLoadPhase &operator=(const ScopedGraphLoadPhase &) = delete;

    private:
        using Clock = std::chrono::steady_clock;

        GraphLoadPhase phase_;
        bool enabled_;
        Clock::time_point start_{};
    };

    template <typename WithRangeFn, typename WithoutRangeFn>
    inline void buildGraphForLoadMode(WithRangeFn &&with_range, WithoutRangeFn &&without_range)
    {
        if (activeLoadMode() == LoadMode::WithoutRange)
        {
            std::forward<WithoutRangeFn>(without_range)();
            return;
        }

        std::forward<WithRangeFn>(with_range)();
    }

    template <typename WithRangeFn, typename WithoutRangeFn>
    inline void buildRangeGraphForLoadMode(WithRangeFn &&with_range, WithoutRangeFn &&without_range)
    {
        if (activeLoadMode() == LoadMode::WithoutRange)
        {
            std::forward<WithoutRangeFn>(without_range)();
            return;
        }

        ScopedGraphLoadPhase timer(GraphLoadPhase::RangeBuild);
        std::forward<WithRangeFn>(with_range)();
    }

} // namespace BI
