#pragma once

#include "stream_pool.cuh"

namespace GLAP
{
    namespace GPU
    {
        // Stream executor for pipeline processing
        class StreamExecutor
        {
        public:
            struct StreamHandle
            {
                int idx;
                cudaStream_t stream;
                cudaEvent_t event;
            };

            StreamExecutor(int num_streams) : rr_cursor(0), use_pool(false)
            {
                // default stream for single-stream case
                if (num_streams == 1)
                {
                    StreamPool::StreamEntry entry{};
                    entry.stream = 0;
                    checkCuda(cudaGetDevice(&entry.device));
                    cudaEventCreateWithFlags(&entry.event, cudaEventDisableTiming);
                    entries.push_back(entry);
                    return;
                }
                if (num_streams > 1)
                {
                    use_pool = true;
                    entries = StreamPool::Instance().acquire(num_streams);
                }
            }
            ~StreamExecutor()
            {
                if (entries.empty())
                    return;
                if (use_pool)
                {
                    for (const auto &entry : entries)
                    {
                        if (entry.stream != 0)
                            cudaStreamSynchronize(entry.stream);
                    }
                    StreamPool::Instance().release(entries);
                    return;
                }
                for (const auto &entry : entries)
                {
                    if (entry.event)
                        cudaEventDestroy(entry.event);
                    if (entry.stream != 0)
                        cudaStreamDestroy(entry.stream);
                }
            }

            // Partition the total data into N chunks for streaming
            static std::vector<MsgChunkInfo> partition(size_t totalSize, int numStreams, size_t postSize, size_t commentSize)
            {
                std::vector<MsgChunkInfo> chunkInfos(numStreams);
                size_t base_chunk = totalSize / numStreams;
                size_t rem = totalSize % numStreams;
                for (int s = 0; s < numStreams; ++s)
                {
                    size_t chunkStart = s * base_chunk + std::min<size_t>(s, rem);
                    size_t chunkEnd = chunkStart + base_chunk + (s < rem ? 1 : 0);
                    chunkEnd = std::min(chunkEnd, totalSize);

                    size_t postChunkStart = std::min(chunkStart, postSize);
                    size_t postChunkEnd = std::min(chunkEnd, postSize);
                    size_t postChunkLen = postChunkEnd > postChunkStart ? postChunkEnd - postChunkStart : 0;

                    size_t commentChunkStart = chunkStart > postSize ? chunkStart - postSize : 0;
                    size_t commentChunkEnd = chunkEnd > postSize ? chunkEnd - postSize : 0;
                    size_t commentChunkLen = commentChunkEnd > commentChunkStart ? commentChunkEnd - commentChunkStart : 0;

                    chunkInfos[s] = {chunkStart, chunkEnd, postChunkStart, postChunkLen, commentChunkStart, commentChunkLen};
                }
                return chunkInfos;
            }

            // Partition the total data into N chunks for streaming
            static std::vector<ChunkInfo> partition(size_t totalSize, int numStreams)
            {
                std::vector<ChunkInfo> chunkInfos(numStreams);
                size_t base_chunk = totalSize / numStreams;
                size_t rem = totalSize % numStreams;
                for (int s = 0; s < numStreams; ++s)
                {
                    size_t chunkStart = s * base_chunk + std::min<size_t>(s, rem);
                    size_t chunkEnd = chunkStart + base_chunk + (s < rem ? 1 : 0);
                    chunkEnd = std::min(chunkEnd, totalSize);

                    chunkInfos[s] = {chunkStart, chunkEnd};
                }
                return chunkInfos;
            }

            // For-each-chunk template: runs the lambda for every stream and chunk
            template <typename ChunkInfo, typename Lambda>
            inline void for_each_chunk(const std::vector<ChunkInfo> &chunkInfos, Lambda &&func)
            {
                for (int s = 0; s < chunkInfos.size(); ++s)
                    func(s, chunkInfos[s], entries[s].stream, entries[s].event);
            }

            // Round-robin acquire of a stream handle
            StreamHandle next()
            {
                uint32_t idx = rr_cursor.fetch_add(1, std::memory_order_relaxed);
                idx = idx % static_cast<uint32_t>(entries.size());
                int s = static_cast<int>(idx);
                return {s, entries[s].stream, entries[s].event};
            }

            // Get handle by index
            StreamHandle at(int s) { return {s, entries[s].stream, entries[s].event}; }

            // Sync all streams
            void sync()
            {
                for (const auto &entry : entries)
                    cudaStreamSynchronize(entry.stream);
            }
            // Sync event for a specific stream
            void sync_event(int s) { cudaEventSynchronize(entries[s].event); }
            void sync_event(int s, cudaEvent_t e) { cudaStreamWaitEvent(entries[s].stream, e, 0); }

            cudaStream_t get_stream(int s) { return entries[s].stream; }
            cudaEvent_t get_event(int s) { return entries[s].event; }
            int num_streams() const { return entries.size(); }

            // Record the stream's paired event and return it
            cudaEvent_t record_event(const StreamHandle &h)
            {
                checkCuda(cudaEventRecord(h.event, h.stream));
                return h.event;
            }

            // Wait on an event (or another stream's event) in the given handle's stream
            void wait_on(const StreamHandle &waiter, cudaEvent_t e)
            {
                checkCuda(cudaStreamWaitEvent(waiter.stream, e, 0));
            }

            void wait_on(const StreamHandle &waiter, const StreamHandle &producer)
            {
                wait_on(waiter, producer.event);
            }

            cudaStream_t get_default_stream() { return entries[0].stream; }
            cudaEvent_t get_default_event() { return entries[0].event; }

        private:
            std::vector<StreamPool::StreamEntry> entries;
            std::atomic<uint32_t> rr_cursor;
            bool use_pool;
        };
    } // namespace GPU
} // namespace GLAP
