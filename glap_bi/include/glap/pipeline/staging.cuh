#pragma once

namespace GLAP
{
    namespace GPU
    {
        // Generic staging handle for overlapping host->device transfers with compute
        struct StagingHandle
        {
            cudaEvent_t readyEvent = nullptr;
            cudaStream_t stream = 0;
            size_t stagedBytes = 0;
            double launchTs = 0.0;
            bool launched = false;

            // Begin staging on a stream (caller is responsible for queuing memcpy work)
            void begin(cudaStream_t stageStream, size_t bytes)
            {
                stream = stageStream;
                stagedBytes = bytes;
                launchTs = timestamp();
                launched = true;
                if (readyEvent == nullptr)
                {
                    cudaEventCreateWithFlags(&readyEvent, cudaEventDisableTiming);
                }
            }

            // Mark staging complete (record event after copies are enqueued)
            void markReady()
            {
                if (launched && readyEvent)
                {
                    cudaEventRecord(readyEvent, stream);
                }
            }

            bool ready() const
            {
                if (!launched || readyEvent == nullptr)
                    return false;
                auto status = cudaEventQuery(readyEvent);
                return status == cudaSuccess;
            }

            // Rough estimate of remaining copy time (ms) based on configured bandwidth
            double remainingMs(double copySpeedBytesPerMs) const
            {
                if (!launched)
                    return 0.0;
                if (ready())
                    return 0.0;
                double elapsedMs = (timestamp() - launchTs) * 1000.0;
                double estimateMs = stagedBytes / copySpeedBytesPerMs;
#ifdef DEBUG_PRINT_HYBRID
                printf(" [StagingHandle] remainingMs: stagedBytes=%zu, copySpeed=%.2f bytes/ms, elapsedMs=%.2f, estimateMs=%.2f\n",
                       stagedBytes, copySpeedBytesPerMs, elapsedMs, estimateMs);
#endif
                return std::max(0.0, estimateMs - elapsedMs);
            }

            // Insert an event wait on the target stream without blocking the host
            void wait(cudaStream_t targetStream) const
            {
                if (launched && readyEvent)
                {
                    cudaStreamWaitEvent(targetStream, readyEvent, 0);
                }
            }

            void syncHost() const
            {
                if (launched && readyEvent)
                    cudaEventSynchronize(readyEvent);
            }

            void release(cudaStream_t streamOverride = 0)
            {
                (void)streamOverride;
                if (readyEvent)
                    cudaEventDestroy(readyEvent);
                readyEvent = nullptr;
                launched = false;
                stagedBytes = 0;
                stream = 0;
                launchTs = 0.0;
            }
        };

        // Basic data structure
    } // namespace GPU
} // namespace GLAP
