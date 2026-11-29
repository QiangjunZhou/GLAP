#pragma once

namespace GLAP
{
    namespace GPU
    {
        // CUDA Async memory pool
        class AsyncMemPool
        {
        public:
            // Singleton instance
            static AsyncMemPool &Instance()
            {
                static AsyncMemPool pool;
                return pool;
            }

            // Async allocate memory on the given stream
            void malloc(void **ptr, size_t bytes, cudaStream_t stream = 0)
            {
                if (use_custom_pool)
                {
                    checkCuda(cudaMallocFromPoolAsync(ptr, bytes, mempool, stream));
                }
                else
                {
                    checkCuda(cudaMallocAsync(ptr, bytes, stream));
                }
            }

            // Async free memory on the given stream
            void free(void *ptr, cudaStream_t stream = 0)
            {
                if (!ptr)
                    return;
                checkCuda(cudaFreeAsync(ptr, stream));
            }

            // Set to use a custom pool instead of default
            void useCustomPool(size_t poolSize = 0)
            {
                if (!use_custom_pool)
                {
                    cudaMemPoolProps props = {};
                    props.allocType = cudaMemAllocationTypePinned;
                    props.handleTypes = cudaMemHandleTypeNone;
                    props.location.type = cudaMemLocationTypeDevice;
                    props.location.id = 0;
                    cudaMemPool_t p;
                    checkCuda(cudaMemPoolCreate(&p, &props));
                    if (poolSize > 0)
                        checkCuda(cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &poolSize));
                    mempool = p;
                    use_custom_pool = true;
                }
            }

            // Dynamically tune the pool threshold by workload peak/input size
            void autoTunePoolThreshold(size_t total_peak, size_t total_input_bytes, double alpha = 2.0, size_t minPool = 512ull << 20, size_t maxPool = 18ull << 30)
            {
                size_t est = std::max(total_peak, size_t(alpha * total_input_bytes));
                est = std::max(est, minPool);
                est = std::min(est, maxPool);
                useCustomPool(est);
            }

            // Get the pool object
            cudaMemPool_t getPool() { return mempool; }

            // Cleanup at process exit
            ~AsyncMemPool()
            {
                if (use_custom_pool && mempool)
                    checkCuda(cudaMemPoolDestroy(mempool));
            }

        private:
            AsyncMemPool() : mempool(nullptr), use_custom_pool(false)
            {
                // Default: use default device pool (no need to create/destroy)
            }
            AsyncMemPool(const AsyncMemPool &) = delete;
            void operator=(const AsyncMemPool &) = delete;

            cudaMemPool_t mempool;
            bool use_custom_pool;
        };

        // Host memory pool
        class HostMemPool
        {
        public:
            // Singleton instance
            static HostMemPool &Instance()
            {
                static HostMemPool pool;
                return pool;
            }

            // Allocate pinned host memory from the pool or system
            void malloc(void **ptr, size_t bytes)
            {
                if (!ptr)
                    return;
                if (!use_custom_pool_)
                {
                    // If not using custom pool, always allocate directly
                    checkCuda(cudaMallocHost(ptr, bytes));
                    return;
                }
                // Otherwise, use the pool (reuse or allocate)
                std::scoped_lock lock{latch_};
                for (auto it = free_list_.begin(); it != free_list_.end(); ++it)
                {
                    if (it->second >= bytes)
                    {
                        *ptr = it->first;
                        free_list_.erase(it);
                        return;
                    }
                }
                checkCuda(cudaMallocHost(ptr, bytes));
            }

            // Return pinned host memory to the pool or system
            void free(void *ptr, size_t bytes)
            {
                if (!ptr)
                    return;
                if (!use_custom_pool_)
                {
                    // Directly free if not using custom pool
                    checkCuda(cudaFreeHost(ptr));
                    return;
                }
                // Otherwise, return to the pool
                std::scoped_lock lock{latch_};
                free_list_.emplace_back(ptr, bytes);
            }

            // Enable custom pool and optionally pre-allocate some memory
            void useCustomPool(size_t totalBytes = 0)
            {
                std::scoped_lock lock{latch_};
                if (!use_custom_pool_)
                {
                    use_custom_pool_ = true;
                    if (totalBytes > 0)
                    {
                        void *ptr = nullptr;
                        checkCuda(cudaMallocHost(&ptr, totalBytes));
                        free_list_.emplace_back(ptr, totalBytes);
                    }
                }
            }

            // Shutdown the pool and free all pooled memory
            void shutdownPool()
            {
                std::scoped_lock lock{latch_};
                if (use_custom_pool_)
                {
                    for (auto &buf : free_list_)
                    {
                        // printf("HostMemPool: Freeing pooled buffer %p of size %zu\n", buf.first, buf.second);
                        checkCuda(cudaFreeHost(buf.first));
                    }
                    free_list_.clear();
                    use_custom_pool_ = false;
                }
            }

            // Cleanup at process exit
            ~HostMemPool()
            {
                std::scoped_lock lock{latch_};
                // Only need to free buffers if using the pool
                if (use_custom_pool_)
                {
                    for (auto &buf : free_list_)
                    {
                        checkCuda(cudaFreeHost(buf.first));
                    }
                }
            }

        private:
            HostMemPool() : use_custom_pool_(false) {}
            HostMemPool(const HostMemPool &) = delete;
            void operator=(const HostMemPool &) = delete;

            std::vector<std::pair<void *, size_t>> free_list_;
            std::mutex latch_;
            bool use_custom_pool_;
        };
    } // namespace GPU
} // namespace GLAP
