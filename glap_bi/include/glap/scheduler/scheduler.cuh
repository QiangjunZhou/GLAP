#pragma once

#include <algorithm>
#include <vector>

#include "types.cuh"

namespace GLAP
{
    namespace Hybrid
    {
        // Scheduler for backend selection
        class Scheduler
        {
        public:
            enum Strategy
            {
                CPU_ONLY,
                GPU_ONLY,
                AUTO
            };

            Scheduler(Strategy strategy = AUTO) : strategy(strategy) {}

            void setStrategy(Strategy strategy) { this->strategy = strategy; }

            Strategy getStrategy() const { return strategy; }

            void setPlacementSummary(PlacementSummary *placementSummary) { placementSummary_ = placementSummary; }

            void recordPlacement(OperationType opType, Backend backend)
            {
                if (placementSummary_ != nullptr)
                {
                    placementSummary_->record(opType, backend);
                }
            }

            // Record the current free GPU memory (bytes)
            void recordFreeGPUMemory()
            {
                recordedFreeGPUMemory = getFreeGPUMemory();
                recordedSet = true;
            }

            void clearRecordedFreeGPUMemory() { recordedSet = false; }

            // Helper: check if data fits GPU memory (80% threshold)
            bool canUseGPU(size_t dataSize, double threshold = 0.8) const
            {
                if (recordedSet)
                    return dataSize < recordedFreeGPUMemory * threshold;
                return dataSize < getFreeGPUMemory() * threshold;
            }

            // Advanced backend selection based on ScheduleInfo
            Backend chooseBackend(const ScheduleInfo &info)
            {

                // 1. Force CPU only
                if (strategy == CPU_ONLY)
                {
                    return Backend::CPU;
                }
                // 2. Force GPU only, but must check memory size
                if (strategy == GPU_ONLY)
                {
                    return canUseGPU(info.dataSize) ? Backend::GPU : Backend::CPU;
                }

                // 3. User preference under AUTO (needs check for GPU)
                if (strategy == AUTO && info.hasUserPreference)
                {
                    if (info.preferredBackend == Backend::GPU)
                        return canUseGPU(info.dataSize) ? Backend::GPU : Backend::CPU;
                    return Backend::CPU;
                }

                // 4. Data complexity check
                if (info.dataComplexity == DataComplexity::Complex)
                {
                    return Backend::CPU;
                }

                // 5. Operation-specific decisions
                switch (info.opType)
                {
                case OperationType::Projection:
                    {
                        return canUseGPU(2 * info.dataSize) ? Backend::GPU : Backend::CPU;
                    }
                    break;

                case OperationType::Filter:
                    {
                        return canUseGPU(2 * info.dataSize) ? Backend::GPU : Backend::CPU;
                    }
                    break;

                case OperationType::Aggregate:
                    {
                        return canUseGPU(2 * info.dataSize) ? Backend::GPU : Backend::CPU;
                    }
                    break;

                case OperationType::GroupBy:
                    {
                        return canUseGPU(2 * info.dataSize) ? Backend::GPU : Backend::CPU;
                    }
                    break;

                case OperationType::TopK:
                    {
                        return canUseGPU(2 * info.dataSize) ? Backend::GPU : Backend::CPU;
                    }
                    break;

                case OperationType::Traversal:
                    {
                        if (info.src == 0 || info.edges == 0)
                        {
                            return Backend::CPU;
                        }

                        if (cfg.block_size == 0 || cfg.sm_count == 0)
                        {
                            return Backend::CPU;
                        }

                        size_t P = (info.src + cfg.block_size - 1) / cfg.block_size;
                        double R = static_cast<double>(info.edges) / static_cast<double>(info.src);
                        bool prefer_gpu = false;

                        if (P >= cfg.sm_count)
                        {
                            if (R >= cfg.traversal_r_case1_gpu)
                            {
                                prefer_gpu = true;
                            }
                            else if (R <= cfg.traversal_r_case1_cpu)
                            {
                                prefer_gpu = false;
                            }
                            else
                            {
                                prefer_gpu = false;
                            }
                        }
                        else
                        {
                            if (info.atomic_process)
                            {
                                prefer_gpu = false;
                            }
                            else
                            {
                                const double u = static_cast<double>(cfg.sm_count) / static_cast<double>(P);
                                prefer_gpu = (R >= cfg.traversal_alpha * u);
                            }
                        }


                        if (prefer_gpu && canUseGPU(info.dataSize))
                        {
                            return Backend::GPU;
                        }
                        return Backend::CPU;
                        break;
                    }

                default:
                    // Default to CPU for other operations
                    break;
                }
                return Backend::CPU;
            }

            // Decide for a pipeline group: judge by peakSize
            Backend chooseBackendForPipelineGroup(size_t peakSize, DataComplexity dataComplexity, std::vector<OperationType> &ops,
                                                  const std::vector<ScheduleInfo> &infos = {})
            {
                if (strategy == CPU_ONLY)
                {
                    return Backend::CPU;
                }
                if (strategy == GPU_ONLY)
                {
                    return canUseGPU(peakSize) ? Backend::GPU : Backend::CPU;
                }
                if (dataComplexity == DataComplexity::Complex)
                {
                    return Backend::CPU;
                }
                auto op_num = ops.size();
                std::vector<Backend> backends;
                backends.reserve(op_num);
                for (std::size_t op_i = 0; op_i < op_num; ++op_i)
                {
                    ScheduleInfo info;
                    if (!infos.empty())
                    {
                        info = infos[op_i];
                    }
                    else
                    {
                        // half of the peak
                        info = ScheduleInfo(peakSize / 2, ops[op_i], dataComplexity);
                    }
                    auto backend = chooseBackend(info);
                    backends.push_back(backend);
                }
                // if GPU >= CPU, use GPU
                auto gpu_num = std::count(backends.begin(), backends.end(), Backend::GPU);
                if (2 * gpu_num >= op_num)
                {
                    return Backend::GPU;
                }
                else
                {
                    return Backend::CPU;
                }
            }

        private:
            Strategy strategy;
            bool recordedSet = false;
            size_t recordedFreeGPUMemory = 0;
            PlacementSummary *placementSummary_ = nullptr;
        };
    } // namespace Hybrid
} // namespace GLAP
