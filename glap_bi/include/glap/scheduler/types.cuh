#pragma once

#include <cstddef>
#include <array>
#include <functional>
#include <random>
#include <tuple>
#include <vector>

/* Scheduler */
namespace GLAP
{
    // Hybrid CPU/GPU scheduling components
    namespace Hybrid
    {

// Define each enum member once
#define FOREACH_OPERATION_TYPE(OP) \
    OP(Projection)                 \
    OP(Filter)                     \
    OP(GroupBy)                    \
    OP(Aggregate)                  \
    OP(TopK)                       \
    OP(Traversal)

        // Operation types for scheduling decisions
        enum class OperationType
        {
#define OP(name) name,
            FOREACH_OPERATION_TYPE(OP)
#undef OP
                Count // sentinel for number of entries
        };

        // Generate matching string literals
        static constexpr const char *OperationTypeNames[] = {
#define OP(name) #name,
            FOREACH_OPERATION_TYPE(OP)
#undef OP
        };

        // Convert enum to C-string, safe against out-of-range
        inline const char *to_string(OperationType op) noexcept
        {
            auto idx = static_cast<std::size_t>(op);
            return (idx < static_cast<std::size_t>(OperationType::Count))
                       ? OperationTypeNames[idx]
                       : "Unknown";
        }

        // Simple enum to identify backend
        enum class Backend
        {
            CPU,
            GPU
        };

        inline const char *to_string(Backend backend) noexcept
        {
            switch (backend)
            {
            case Backend::CPU:
                return "CPU";
            case Backend::GPU:
                return "GPU";
            default:
                return "Unknown";
            }
        }

        // Data type complexity for scheduling decisions
        enum class DataComplexity
        {
            Simple, // Primitive types, fixed-size small structs
            Complex // Strings, variable-length data, complex objects
        };

        // Structure to hold scheduling information
        struct ScheduleInfo
        {
            size_t dataSize;               // Size of data in bytes
            OperationType opType;          // Type of operation
            DataComplexity dataComplexity; // Complexity of data type
            Backend preferredBackend;      // User-specified preferred backend (optional)
            bool hasUserPreference;        // Whether user specified a preferred backend
            // Runtime inputs
            size_t src = 0;
            size_t edges = 0;
            bool atomic_process = false;
            // Optional readiness probe to support overlap-aware scheduling
            bool hasReadinessProbe = false;
            size_t stagingSize = 0;                   // size of switching data
            std::function<bool()> isReady;            // true if data is ready on target device
            std::function<double()> remainingReadyMs; // estimated remaining time to ready (ms)
            std::function<void()> waitUntilReady;     // action to wait/insert dependency

            // Default constructor
            ScheduleInfo()
                : dataSize(0),
                  opType(OperationType::Filter),
                  dataComplexity(DataComplexity::Simple),
                  preferredBackend(Backend::GPU),
                  hasUserPreference(false) {}

            // Constructor with basic parameters
            ScheduleInfo(size_t size, OperationType op, DataComplexity complexity,
                         Backend preferred = Backend::GPU, bool hasPreference = false)
                : dataSize(size),
                  opType(op),
                  dataComplexity(complexity),
                  preferredBackend(preferred),
                  hasUserPreference(hasPreference) {}

            // Constructor that also sets readiness probe/callbacks
            ScheduleInfo(size_t size, OperationType op, DataComplexity complexity,
                         bool hasReadiness, size_t stagingSize,
                         std::function<bool()> isReadyFn,
                         std::function<double()> remainingReadyFn,
                         std::function<void()> waitUntilReadyFn,
                         Backend preferred = Backend::GPU, bool hasPreference = false)
                : dataSize(size),
                  opType(op),
                  dataComplexity(complexity),
                  preferredBackend(preferred),
                  hasUserPreference(hasPreference),
                  hasReadinessProbe(hasReadiness),
                  stagingSize(stagingSize),
                  isReady(std::move(isReadyFn)),
                  remainingReadyMs(std::move(remainingReadyFn)),
                  waitUntilReady(std::move(waitUntilReadyFn))
            {
            }
        };

        // Attach a staging readiness probe to a schedule info entry
        inline void attachStagingProbe(ScheduleInfo &info,
                                       GPU::StagingHandle &staging,
                                       size_t stagingSize,
                                       double copySpeedBytesPerMs,
                                       cudaStream_t waitStream)
        {
            info.hasReadinessProbe = true;
            info.stagingSize = stagingSize;

            info.isReady = [&staging]()
            { return staging.ready(); };

            double speed = copySpeedBytesPerMs;
            info.remainingReadyMs = [&staging, speed]()
            { return staging.remainingMs(speed); };

            info.waitUntilReady = [&staging, waitStream]()
            { staging.wait(waitStream); };
        }

        // Minimal pipeline descriptor
        struct PipelineSpec
        {
            // Contiguous indices in execution order, e.g. {0,1,2}
            std::vector<std::size_t> opIndices;
            size_t peakSize = 0;
            DataComplexity complexity = DataComplexity::Simple;
        };

        // One-step decision result
        struct StepDecision
        {
            std::vector<std::size_t> indices; // indices (pipeline or single op)
            Backend backend;                  // chosen backend for this step
            size_t inputSize = 0;             // input size fed into the first op in 'indices'
            bool waitBeforeExecute = false;   // whether caller should wait for readiness
            std::function<void()> waitFn;     // readiness wait action (optional)
        };

        struct PlacementCount
        {
            std::size_t cpu_count = 0;
            std::size_t gpu_count = 0;

            void record(Backend backend)
            {
                if (backend == Backend::GPU)
                {
                    ++gpu_count;
                }
                else
                {
                    ++cpu_count;
                }
            }

            std::size_t total_count() const noexcept
            {
                return cpu_count + gpu_count;
            }

            double gpu_ratio() const noexcept
            {
                const auto total = total_count();
                return total == 0 ? 0.0 : static_cast<double>(gpu_count) / static_cast<double>(total);
            }

            double cpu_ratio() const noexcept
            {
                const auto total = total_count();
                return total == 0 ? 0.0 : static_cast<double>(cpu_count) / static_cast<double>(total);
            }
        };

        class PlacementSummary
        {
        public:
            void record(OperationType opType, Backend backend)
            {
                counts_[static_cast<std::size_t>(opType)].record(backend);
            }

            const PlacementCount &get(OperationType opType) const noexcept
            {
                return counts_[static_cast<std::size_t>(opType)];
            }

            bool empty() const noexcept
            {
                for (const auto &count : counts_)
                {
                    if (count.total_count() > 0)
                    {
                        return false;
                    }
                }
                return true;
            }

        private:
            std::array<PlacementCount, static_cast<std::size_t>(OperationType::Count)> counts_{};
        };

        /**
         * @brief Picks random intervals from a range.
         *
         * This function generates a specified number of random intervals of a given length
         * from a range of integers. Each interval is represented as a tuple of two integers,
         * where the first integer is the starting point and the second integer is the ending
         * point of the interval.
         *
         * @param n The upper limit of the range from which intervals are picked.
         * @param k The number of random intervals to generate.
         * @param sample_n The length of each interval.
         * @return A vector of tuples, where each tuple contains the start and end of a random interval.
         *
         * @note The function ensures that the intervals do not exceed the specified range.
         */
        std::vector<std::tuple<int, int>> pickRandomIntervals(int n, int k, int sample_n)
        {
            std::vector<std::tuple<int, int>> res;
            int max_start = n - sample_n + 1;

            std::random_device rd;
            std::mt19937 gen(rd());
            std::uniform_int_distribution<> distrib(0, max_start);

            for (int i = 0; i < k; ++i)
            {
                int start = distrib(gen);
                res.push_back(std::make_tuple(start, start + sample_n - 1));
            }
            return res;
        }

    } // namespace Hybrid
} // namespace GLAP
