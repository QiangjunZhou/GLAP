#pragma once

#include "chunking.cuh"

namespace GLAP
{
    namespace GPU
    {
        // Stream pool for reusing CUDA streams across queries
        class StreamPool
        {
        public:
            struct StreamEntry
            {
                cudaStream_t stream;
                cudaEvent_t event;
                int device;
            };

            static StreamPool &Instance()
            {
                static StreamPool pool;
                return pool;
            }

            std::vector<StreamEntry> acquire(int num_streams)
            {
                std::vector<StreamEntry> entries;
                if (num_streams <= 0)
                    return entries;
                entries.reserve(num_streams);

                int device = 0;
                checkCuda(cudaGetDevice(&device));

                {
                    std::scoped_lock lock{latch_};
                    auto &free_list = free_lists_[device];
                    while (!free_list.empty() && entries.size() < static_cast<size_t>(num_streams))
                    {
                        entries.push_back(free_list.back());
                        free_list.pop_back();
                    }
                }

                int to_create = num_streams - static_cast<int>(entries.size());
                if (to_create > 0)
                {
                    int current = device;
                    checkCuda(cudaGetDevice(&current));
                    if (current != device)
                        checkCuda(cudaSetDevice(device));
                    for (int i = 0; i < to_create; ++i)
                    {
                        cudaStream_t stream;
                        cudaEvent_t event;
                        checkCuda(cudaStreamCreate(&stream));
                        checkCuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
                        entries.push_back({stream, event, device});
                    }
                    if (current != device)
                        checkCuda(cudaSetDevice(current));
                }

                return entries;
            }

            void release(const std::vector<StreamEntry> &entries)
            {
                if (entries.empty())
                    return;
                std::scoped_lock lock{latch_};
                for (const auto &entry : entries)
                {
                    if (entry.stream == 0)
                        continue;
                    free_lists_[entry.device].push_back(entry);
                }
            }

            ~StreamPool()
            {
                for (auto &kv : free_lists_)
                {
                    int device = kv.first;
                    auto &entries = kv.second;
                    int current = device;
                    checkCuda(cudaGetDevice(&current));
                    if (current != device)
                        checkCuda(cudaSetDevice(device));
                    for (const auto &entry : entries)
                    {
                        if (entry.event)
                            cudaEventDestroy(entry.event);
                        if (entry.stream != 0)
                            cudaStreamDestroy(entry.stream);
                    }
                    if (current != device)
                        checkCuda(cudaSetDevice(current));
                }
            }

        private:
            StreamPool() = default;
            StreamPool(const StreamPool &) = delete;
            StreamPool &operator=(const StreamPool &) = delete;

            std::mutex latch_;
            std::unordered_map<int, std::vector<StreamEntry>> free_lists_;
        };
    } // namespace GPU
} // namespace GLAP
