#pragma once

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

#include "scheduler.cuh"

namespace GLAP
{
    namespace Hybrid
    {
        // The dynamic scheduler: decide -> execute externally -> commit -> next
        class DynamicScheduler
        {
        public:
            DynamicScheduler(Scheduler &scheduler,
                             std::vector<OperationType> plan,
                             std::vector<ScheduleInfo> perOpInfos,
                             std::vector<PipelineSpec> pipelines)
                : scheduler_(scheduler),
                  plan_(std::move(plan)),
                  infos_(std::move(perOpInfos))
            {
                const std::size_t n = plan_.size();
                if (n == 0)
                    throw std::runtime_error("DynamicScheduler: empty plan");

                if (infos_.size() < n)
                    infos_.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    infos_[i].opType = plan_[i]; // ensure opType is correct
                }

                // Register pipelines, validate contiguity & overlap
                std::vector<bool> claimed(n, false);
                for (const auto &p : pipelines)
                {
                    if (p.opIndices.empty())
                        continue;

                    std::vector<std::size_t> idx = p.opIndices;
                    std::sort(idx.begin(), idx.end());
                    for (std::size_t k = 1; k < idx.size(); ++k)
                    {
                        if (idx[k] != idx[k - 1] + 1)
                            throw std::runtime_error("DynamicScheduler: pipeline indices must be contiguous");
                    }
                    for (auto id : idx)
                    {
                        if (id >= n)
                            throw std::runtime_error("DynamicScheduler: pipeline index out of range");
                        if (claimed[id])
                            throw std::runtime_error("DynamicScheduler: overlapping pipelines are not allowed");
                    }
                    for (auto id : idx)
                        claimed[id] = true;

                    pipelineStarts_.emplace(idx.front(), PipelineSpec{idx, p.peakSize, p.complexity});
                }
            }

            void setInitialInputSize(size_t bytes) { infos_.front().dataSize = bytes; }
            bool hasNext() const noexcept { return cursor_ < plan_.size(); }

            // Decide the *next* step (pipeline at cursor_ if present, else single op)
            StepDecision decideNext() const
            {
                ensureHasNext_();

                auto applyReadiness = [&](StepDecision &step, const ScheduleInfo &info)
                {
                    if (step.backend != Backend::GPU || !info.hasReadinessProbe || !info.isReady)
                        return;
                    if (info.isReady && info.isReady())
                        return;
                    if ((info.hasUserPreference && info.preferredBackend == Backend::GPU) ||
                        scheduler_.getStrategy() == Scheduler::GPU_ONLY)
                    {
                        step.waitBeforeExecute = static_cast<bool>(info.waitUntilReady);
                        step.waitFn = info.waitUntilReady;
                        return;
                    }

                    double remaining = info.remainingReadyMs ? info.remainingReadyMs() : 0.0;
                    // cost to switch
                    double cpuFallbackMs = info.stagingSize > 0 ? static_cast<double>(info.stagingSize) / static_cast<double>(cfg.copy_speed) : 0.0;

                    if (remaining > cpuFallbackMs)
                    {
                        step.backend = Backend::CPU;
                        step.waitBeforeExecute = false;
                        step.waitFn = nullptr;
                    }
                    else
                    {
                        step.waitBeforeExecute = static_cast<bool>(info.waitUntilReady);
                        step.waitFn = info.waitUntilReady;
                    }
                };

                StepDecision step;
                ScheduleInfo apply_info;
                if (auto it = pipelineStarts_.find(cursor_); it != pipelineStarts_.end())
                {
                    const auto &pipe = it->second;

                    std::vector<OperationType> ops;
                    std::vector<ScheduleInfo> infos;
                    ops.reserve(pipe.opIndices.size());
                    infos.reserve(pipe.opIndices.size());
                    for (auto id : pipe.opIndices)
                    {
                        ops.push_back(plan_[id]);
                        infos.push_back(infos_[id]);
                    }

                    // chooseBackendForPipelineGroup takes non-const ref, so copy
                    std::vector<OperationType> opsForDecision = ops;
                    Backend b = scheduler_.chooseBackendForPipelineGroup(pipe.peakSize,
                                                                         pipe.complexity,
                                                                         opsForDecision,
                                                                         infos);

                    size_t inSize = infos[0].dataSize;
                    step = StepDecision{pipe.opIndices, b, inSize};
                    apply_info = infos.front();
                }
                else
                {
                    const auto &info = infos_[cursor_];
                    Backend b = scheduler_.chooseBackend(info);
                    step = StepDecision{{cursor_}, b, info.dataSize};
                    apply_info = info;
                }
                // Apply readiness probe if needed
                if (scheduler_.getStrategy() != Scheduler::CPU_ONLY)
                {
                    applyReadiness(step, apply_info);
                }
                for (auto index : step.indices)
                {
                    scheduler_.recordPlacement(plan_[index], step.backend);
                }
                return step;
            }

            // Commit the result of executing the decided step and propagate produced size
            void commit(const StepDecision &step, size_t producedSize)
            {
                ensureHasNext_();
                if (step.indices.empty() || step.indices.front() != cursor_)
                {
                    throw std::runtime_error("DynamicScheduler::commit: step does not start at current cursor");
                }
                std::size_t last = step.indices.back();
                cursor_ = last + 1;

                if (cursor_ < infos_.size())
                {
                    infos_[cursor_].dataSize = producedSize; // feed downstream
                }
            }

            // Optional accessors
            const std::vector<ScheduleInfo> &infos() const noexcept { return infos_; }
            std::size_t cursor() const noexcept { return cursor_; }

        private:
            void ensureHasNext_() const
            {
                if (!hasNext())
                    throw std::runtime_error("DynamicScheduler: no more steps");
            }

            Scheduler &scheduler_;
            std::vector<OperationType> plan_;
            std::vector<ScheduleInfo> infos_;
            std::unordered_map<std::size_t, PipelineSpec> pipelineStarts_; // keyed by first index
            std::size_t cursor_ = 0;
        };
    } // namespace Hybrid
} // namespace GLAP
