#pragma once

#include "gpu_types.cuh"

namespace GLAP
{
    namespace GPU
    {
        // Projection kernel with indices input
        template <typename T, typename R, typename SelectorFunctor>
        __global__ void projectionKernelWithIndices(const T *input, R *output, uint32_t size, SelectorFunctor selector)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size)
            {
                output[idx] = selector(input[idx]);
            }
        }

        // Projection kernel without indices input
        template <typename R, typename SelectorFunctor>
        __global__ void projectionKernel(R *output, uint32_t size, SelectorFunctor selector)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size)
            {
                output[idx] = selector(idx);
            }
        }

        // Global count/reduce kernel with shared memory optimization
        // T: Input data type
        // CounterT: Counter type (uint32_t or uint64_t)
        // PredicateFunctor: Filter predicate type
        template <typename T, typename CounterT, typename PredicateFunctor>
        __global__ void countReduceKernel(const T *input, uint32_t size, CounterT *counter, PredicateFunctor predicate)
        {
            // Use shared memory to reduce global atomic operations
            __shared__ uint32_t sharedCounter;

            // Initialize shared memory counter
            if (threadIdx.x == 0)
            {
                sharedCounter = 0;
            }
            __syncthreads();

            // Each thread processes one element
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size && predicate(input[idx]))
            {
                // Increment the counter within the thread block
                atomicAdd(&sharedCounter, 1);
            }

            __syncthreads();

            // Only one thread in each thread block updates the global counter
            if (threadIdx.x == 0 && sharedCounter > 0)
            {
                // Uses the appropriate overloaded atomicAddWrapper function
                atomicAddWrapper(counter, sharedCounter);
            }
        }

        // Filter kernel
        template <typename T, typename PredicateFunctor>
        __global__ void filterKernel(const T *input, uint32_t *indices, uint32_t size, PredicateFunctor predicate)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

            if (idx < size)
            {
                indices[idx] = predicate(input[idx]) ? 1 : 0;
            }
        }

        // Gather kernel
        template <typename T>
        __global__ void gatherKernel(
            const T *input,
            const uint32_t *indices,
            T *result,
            uint32_t size)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size)
            {
                // If the current element is selected (indices[idx] > 0)
                // if (indices[idx] > 0)
                if (idx == 0 && indices[idx] > 0 ||
                    idx > 0 && indices[idx] > indices[idx - 1])
                {
                    // Calculate the position of this element in the result array
                    // Note: The values in the indices array are prefix sums, so subtract 1
                    uint32_t result_idx = indices[idx] - 1;
                    result[result_idx] = input[idx];
                }
            }
        }

        // GroupBy related kernels
        template <typename T, typename K, typename KeySelectorFunctor>
        __global__ void computeKeysKernel(const T *input, K *keys, uint32_t size, KeySelectorFunctor keySelector)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size)
            {
                keys[idx] = keySelector(input[idx]);
            }
        }

        // Boundary recognition kernel: marks the start of a group rather than the end
        template <typename K>
        __global__ void computeGroupStartsKernel(K *keys, uint32_t *boundaries, uint32_t size)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size)
            {
                // The first element is always the start of a group
                if (idx == 0)
                {
                    boundaries[idx] = 1;
                }
                else
                {
                    // If the current key is different from the previous key, mark it as the start of a group
                    boundaries[idx] = (keys[idx] != keys[idx - 1]) ? 1 : 0;
                }
            }
        }

        // Compute group information (key, start position, and size)
        template <typename K, typename V>
        __global__ void computeGroupInfoKernel(
            uint32_t *boundaries,
            uint32_t *groupIndices,
            K *keys,
            GroupResult<K, V> result,
            uint32_t size,
            uint32_t groupCount)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size)
            {
                // If it is the start of a group
                if (boundaries[idx] == 1)
                {
                    uint32_t groupIdx = groupIndices[idx];
                    // Save the key of the group
                    result.keys.data[groupIdx] = keys[idx];
                    // Save the start position of the group
                    result.starts.data[groupIdx] = idx;

                    // Calculate the size of the group
                    if (groupIdx < groupCount - 1)
                    {
                        // Find the start position of the next group
                        uint32_t nextStart = size; // Default to the end of the array
                        for (uint32_t i = idx + 1; i < size; i++)
                        {
                            if (boundaries[i] == 1)
                            {
                                nextStart = i;
                                break;
                            }
                        }
                        result.sizes.data[groupIdx] = nextStart - idx;
                    }
                    else // Last group
                    {
                        result.sizes.data[groupIdx] = size - idx;
                    }
                }
            }
        }

        // Aggregate kernel
        template <typename K, typename V, typename R, typename AggregatorFunctor>
        __global__ void aggregateKernel(
            const K *keys,
            const V *values,
            const uint32_t *starts,
            const uint32_t *sizes,
            R *result,
            uint32_t groupCount,
            AggregatorFunctor aggregator)
        {
            uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < groupCount)
            {
                // Get the start position and size of the current group
                uint32_t start = starts[idx];
                uint32_t size = sizes[idx];

                // Ensure we do not access invalid memory
                if (size > 0)
                {
                    // Pass the group's values to the aggregator
                    result[idx] = aggregator(keys[idx], values + start, size);
                }
                else
                {
                    // Handle empty group case
                    printf("[W] Aggregate: Group %u is empty\n", idx);
                    // Create default result
                    // Note: In practice, this should be handled based on the R type, here we assume it has a default constructor
                    result[idx] = R();
                }
            }
        }

        template <typename T, typename SelectorFunctor, typename Container>
        void Projection(uint32_t size, SelectorFunctor selector, Container &result, cudaStream_t stream = 0)
        {
            if (size == 0)
            {
                printf("[W] Projection: size is 0.\n");
                return;
            }
            result.resize(size, stream);

            dim3 block(256);
            dim3 grid((size + block.x - 1) / block.x);
            checkCudaDims(grid, block);

            projectionKernel<T, SelectorFunctor><<<grid, block, 0, stream>>>(result.data, size, selector);
        }

        // Filter (Operation fusion) with optional event for safe host access
        // Note: cudaEventSynchronize or cudaStreamSynchronize outside to ensure result.size() is valid
        // Note: free result after use to avoid memory leak
        template <typename T, typename PredicateFunctor>
        void Filter(const DeviceVector<T> &input, PredicateFunctor predicate, DeviceVector<T> &result, cudaStream_t stream = 0, cudaEvent_t sync_event = nullptr)
        {
            uint32_t N = input.size();
            if (N == 0)
                return;

            // Allocate output buffer for result
            // result.allocate(N, stream); // This will change the size of result to N
            // cudaMallocAsync((void **)&result.data, N * sizeof(T), stream);
            result.resize(N, stream); // Ensure size is at least N
            // if (result.data != nullptr)
            //     AsyncMemPool::Instance().free(result.data, stream);
            // AsyncMemPool::Instance().malloc((void **)&result.data, N * sizeof(T), stream);

            uint32_t *d_num_selected = nullptr;
            // cudaMallocAsync((void **)&d_num_selected, sizeof(uint32_t), stream);
            AsyncMemPool::Instance().malloc((void **)&d_num_selected, sizeof(uint32_t), stream);

            // --- CUB: DeviceSelect::If to filter elements ---
            void *d_temp_storage = nullptr;
            size_t temp_storage_bytes = 0;
            cub::DeviceSelect::If(d_temp_storage, temp_storage_bytes, input.data, result.data, d_num_selected, N, predicate, stream);
            // cudaMallocAsync(&d_temp_storage, temp_storage_bytes, stream);
            AsyncMemPool::Instance().malloc(&d_temp_storage, temp_storage_bytes, stream);
            cub::DeviceSelect::If(d_temp_storage, temp_storage_bytes, input.data, result.data, d_num_selected, N, predicate, stream);

            // Resize the result array: d_num_selected is copied asynchronously to result.m_size (host-pinned)
            result.setsize(d_num_selected, stream);

            // If a sync event is provided, record it after setsize copy is issued
            if (sync_event)
            {
                cudaEventRecord(sync_event, stream);
            }

            // Free temporary memory
            // cudaFreeAsync(d_num_selected, stream);
            // cudaFreeAsync(d_temp_storage, stream);
            AsyncMemPool::Instance().free(d_num_selected, stream);
            AsyncMemPool::Instance().free(d_temp_storage, stream);
        }

        // GroupBy (Sort-based)
        template <typename K, typename T, typename KeySelectorFunctor>
        GroupResult<K, T> GroupBy(const DeviceVector<T> &input, KeySelectorFunctor keySelector, cudaStream_t stream = 0)
        {
            // Check if input is empty
            if (input.size() == 0)
            {
                printf("[W] GroupBy: Input is empty.\n");
                GroupResult<K, T> result;
                *result.groupCount = 0;
                return result;
            }

            // 1. Compute the group key for each element
            DeviceVector<K> keys;
            keys.allocate(input.size(), stream);

            dim3 block(256);
            dim3 grid((input.size() + block.x - 1) / block.x);

            computeKeysKernel<<<grid, block, 0, stream>>>(input.data, keys.data, input.size(), keySelector);
            if (stream == 0)
                cudaDeviceSynchronize();

            // 2. Sort keys and rearrange input based on keys
            thrust::sort_by_key(thrust::cuda::par.on(stream), keys.data, keys.data + input.size(), input.data);

            // 3. Compute the boundaries of each group
            DeviceVector<uint32_t> groupBoundaries;
            groupBoundaries.allocate(input.size(), stream);

            computeGroupStartsKernel<<<grid, block, 0, stream>>>(keys.data, groupBoundaries.data, input.size());
            if (stream == 0)
                cudaDeviceSynchronize();

            // 4. Calculate the number of groups and related information
            thrust::device_vector<uint32_t> d_boundaries(groupBoundaries.data, groupBoundaries.data + input.size());
            thrust::device_vector<uint32_t> d_prefixSum(input.size());
            thrust::exclusive_scan(thrust::cuda::par.on(stream), d_boundaries.begin(), d_boundaries.end(), d_prefixSum.begin());

            uint32_t groupCount = d_prefixSum.back() + d_boundaries.back();

            GroupResult<K, T> result;
            *result.groupCount = groupCount;
            result.keys.allocate(groupCount, stream);
            // Reuse the sorted input array
            // result.values = input;
            // Share sorted input without leaking the default m_size
            if (result.values.m_size)
            {
                HostMemPool::Instance().free(result.values.m_size, sizeof(uint32_t));
                result.values.m_size = nullptr;
            }
            result.values.data = input.data;
            result.values.m_size = input.m_size;

            result.sharedValues = true;
            result.starts.allocate(groupCount, stream);
            result.sizes.allocate(groupCount, stream);

            // 5. Compute the group information (key, start position, and size)
            computeGroupInfoKernel<<<grid, block, 0, stream>>>(
                groupBoundaries.data,
                thrust::raw_pointer_cast(d_prefixSum.data()),
                keys.data,
                result,
                input.size(),
                groupCount);
            if (stream == 0)
                cudaDeviceSynchronize();

            // Free
            keys.free(stream);
            groupBoundaries.free(stream);

            return result;
        }

        // Aggregate
        template <typename K, typename V, typename R, typename AggregatorFunctor>
        DeviceVector<R> Aggregate(const GroupResult<K, V> &groups, AggregatorFunctor aggregator, cudaStream_t stream = 0)
        {
            DeviceVector<R> result;
            auto group_cnt = *groups.groupCount;
            result.allocate(group_cnt, stream);
            dim3 block(256);
            dim3 grid((group_cnt + block.x - 1) / block.x);
            aggregateKernel<<<grid, block, 0, stream>>>(
                groups.keys.data,
                groups.values.data,
                groups.starts.data,
                groups.sizes.data,
                result.data,
                group_cnt,
                aggregator);
            if (stream == 0)
                cudaDeviceSynchronize();
            return result;
        }

        // Aggregate: supports pinned host output, for true async DtoH
        template <typename T, typename PredicateFunctor, typename CounterT = uint64_t>
        void Aggregate(const DeviceVector<T> &input, PredicateFunctor predicate, CounterT *h_output, cudaStream_t stream = 0)
        {
            CounterT *d_counter = nullptr;
            // cudaMallocAsync((void **)&d_counter, sizeof(CounterT), stream);
            AsyncMemPool::Instance().malloc((void **)&d_counter, sizeof(CounterT), stream);
            cudaMemsetAsync(d_counter, 0, sizeof(CounterT), stream);

            dim3 block(256);
            dim3 grid((input.size() + block.x - 1) / block.x);
            countReduceKernel<T, CounterT, PredicateFunctor>
                <<<grid, block, 0, stream>>>(input.data, input.size(), d_counter, predicate);

            // Async DtoH, h_output must be pinned host memory for stream async
            cudaMemcpyAsync(h_output, d_counter, sizeof(CounterT), cudaMemcpyDeviceToHost, stream);
            // cudaFreeAsync(d_counter, stream);
            AsyncMemPool::Instance().free(d_counter, stream);

        }

        // Overload for device output (non-blocking, supports streaming and full device-to-host overlap)
        // Writes the aggregate count to the device pointer output
        template <typename T, typename PredicateFunctor, typename CounterT = uint64_t>
        void AggregateDevice(const DeviceVector<T> &input, PredicateFunctor predicate, CounterT *d_output, cudaStream_t stream = 0)
        {
            cudaMemsetAsync(d_output, 0, sizeof(CounterT), stream);

            dim3 block(256);
            dim3 grid((input.size() + block.x - 1) / block.x);
            countReduceKernel<T, CounterT, PredicateFunctor><<<grid, block, 0, stream>>>(input.data, input.size(), d_output, predicate);
        }

        // TopK
        // NOTE: The returned DeviceVector owns a pinned m_size buffer.
        // If you assign this return value into an already-constructed DeviceVector,
        // call dst.free() first (or construct via direct initialization) to avoid leaking the previous m_size.
        template <typename T>
        DeviceVector<T> TopK(const DeviceVector<T> &input, uint32_t k, cudaStream_t stream = 0)
        {
            DeviceVector<T> result;
            result.allocate(k);

            // Use thrust to sort and select top k elements
            thrust::sort(thrust::cuda::par.on(stream), input.data, input.data + input.size());
            thrust::copy(thrust::cuda::par.on(stream), input.data, input.data + k, result.data);

            if (stream == 0)
                cudaDeviceSynchronize();
            return result;
        }

        // Traveral
        // A NullFilter that always returns true, for cases without filtering.
        struct NullFilter
        {
            __device__ __host__ inline bool operator()(uint32_t) const { return true; }
        };

        template <typename VertexIdType, typename SrcFilterFunc, typename DstFilterFunc, typename ProcessFunc>
        __global__ void TraversalEdgesKernel(
            const DeviceEdgeCSR<VertexIdType> edge,
            uint32_t src_begin, uint32_t src_num,
            uint32_t edge_begin,
            SrcFilterFunc src_filter, // filter for src vertex (can be NullFilter)
            DstFilterFunc dst_filter, // filter for dst vertex (can be NullFilter)
            ProcessFunc process       // process function for (src, dst)
        )
        {
            uint32_t local_id = threadIdx.x + blockIdx.x * blockDim.x;

            if (local_id >= src_num)
                return;

            // Apply source vertex filter
            if (!src_filter(local_id))
                return;

            // Get the edge range of src
            uint32_t src = src_begin + local_id;
            uint32_t start = edge.offsets[src] - edge_begin;
            uint32_t end = edge.offsets[src + 1] - edge_begin;

            // Traverse dst-neighbors
            for (uint32_t eid = start; eid < end; ++eid)
            {
                VertexIdType dst = edge.dst[eid];

                // Apply destination vertex filter
                if (!dst_filter(dst))
                    continue;

                // Call user process function
                process(local_id, dst);
            }
        }

        /**
         * Traverse edges of a CSR graph for a given source vertex range, with flexible filtering and processing.
         *
         * @param edge       DeviceEdgeCSR (CSR format)
         * @param src_begin  Source range begin (inclusive)
         * @param src_end    Source range end (exclusive)
         * @param src_filter __device__ functor or lambda: bool(src)
         * @param dst_filter __device__ functor or lambda: bool(dst)
         * @param process    __device__ functor or lambda: void(src, dst)
         * @param stream     CUDA stream
         */
        template <typename VertexIdType, typename SrcFilterFunc, typename DstFilterFunc, typename ProcessFunc>
        void TraversalEdges(
            const DeviceEdgeCSR<VertexIdType> &edge,
            uint32_t src_begin, uint32_t src_num,
            uint32_t edge_begin, uint32_t edge_num,
            SrcFilterFunc src_filter,
            DstFilterFunc dst_filter,
            ProcessFunc process,
            cudaStream_t stream = 0)
        {
            if (src_num == 0)
                return;

            constexpr uint32_t block_size = 256;
            uint32_t grid_size = (src_num + block_size - 1) / block_size;

            TraversalEdgesKernel<VertexIdType, SrcFilterFunc, DstFilterFunc, ProcessFunc>
                <<<grid_size, block_size, 0, stream>>>(
                    edge, src_begin, src_num, edge_begin,
                    src_filter, dst_filter, process);
        }

        // Kernel reading an explicit src list
        template <typename VertexIdType, typename DstFilterFunc>
        __global__ void TraversalCountFromListKernel(
            const DeviceEdgeCSR<VertexIdType> edge,
            const uint32_t *__restrict__ srcs, uint32_t nsrc,
            DstFilterFunc dst_filter,
            uint32_t *__restrict__ outCounts)
        {
            const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i >= nsrc)
                return;

            const uint32_t src = srcs[i];
            const uint32_t start = edge.offsets[src];
            const uint32_t end = edge.offsets[src + 1];

            uint32_t c = 0;
            for (uint32_t eid = start; eid < end; ++eid)
            {
                auto dst = edge.dst[eid];
                if (dst_filter(dst))
                    ++c;
            }
            outCounts[i] = c;
        }

        /**
         * TraversalCount: Variant of Aggregate that counts the number of traversed edges per source vertex.
         * Traverse edges of a CSR graph for a given list of source vertices, applying a destination filter.
         *
         * @param edge       DeviceEdgeCSR (CSR format)
         * @param srcList    A DeviceVector containing the list of source vertices.
         * @param dst_filter __device__ functor or lambda: bool(dst)
         * @param outCounts  A DeviceVector where the traversal counts will be stored.
         * @param stream     CUDA stream
         *
         * @note This function allocates memory for the output counts and launches a
         *       kernel to perform the traversal counting.
         */
        template <typename VertexIdType, typename DstFilterFunc>
        void TraversalCount(
            const DeviceEdgeCSR<VertexIdType> &edge,
            const DeviceVector<uint32_t> &srcList,
            DstFilterFunc dst_filter,
            DeviceVector<uint32_t> &outCounts,
            cudaStream_t stream = 0)
        {
            const uint32_t n = static_cast<uint32_t>(srcList.size());

            outCounts.allocate(n, stream);

            constexpr uint32_t block_size = 256;
            const uint32_t grid_size = (n + block_size - 1) / block_size;

            TraversalCountFromListKernel<VertexIdType, DstFilterFunc>
                <<<grid_size, block_size, 0, stream>>>(
                    edge, srcList.data, n, dst_filter, outCounts.data);
        }

        template <typename RangeIndex, typename ProcessFunc>
        __global__ void TraversalRangeKernel(
            const RangeIndex index,
            uint32_t src_begin,
            uint32_t src_num,
            ProcessFunc process)
        {
            uint32_t local_id = blockIdx.x * blockDim.x + threadIdx.x;
            if (local_id >= src_num)
                return;

            uint32_t src = src_begin + local_id;
            uint32_t dst_begin = index.offsets[src];
            uint32_t dst_end = index.offsets[src + 1];

            // One call per source
            process(src, dst_begin, dst_end);
        }

        template <typename RangeIndex, typename ProcessFunc>
        void TraversalRange(
            const RangeIndex &index,
            uint32_t src_begin,
            uint32_t src_end,
            ProcessFunc process,
            cudaStream_t stream = 0)
        {
            if (src_begin >= src_end)
                return;

            uint32_t src_num = src_end - src_begin;

            constexpr uint32_t block_size = 256;
            uint32_t grid_size = (src_num + block_size - 1) / block_size;

            TraversalRangeKernel<RangeIndex, ProcessFunc>
                <<<grid_size, block_size, 0, stream>>>(
                    index,
                    src_begin,
                    src_num,
                    process);
        }
    }
}
