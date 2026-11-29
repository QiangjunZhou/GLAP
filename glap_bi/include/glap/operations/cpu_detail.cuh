#pragma once

namespace GLAP
{

    namespace CPU
    {
        // Internal implementation details
        namespace detail
        {
            // Sequential implementation of projection
            template <typename T, typename R>
            std::vector<R> ProjectionSequential(const std::vector<T> &input, std::function<R(const T &)> selector)
            {
                std::vector<R> result;
                result.reserve(input.size());

                for (const auto &item : input)
                {
                    result.push_back(selector(item));
                }

                return result;
            }

            // Parallel implementation of projection
            template <typename T, typename R>
            std::vector<R> ProjectionParallel(const std::vector<T> &input, std::function<R(const T &)> selector)
            {
                std::vector<R> result;
                result.reserve(input.size());


#pragma omp parallel
                {
                    // Thread-local vector to avoid contention
                    std::vector<R> thread_result;
                    thread_result.reserve(input.size() / omp_get_num_threads() + 1);

#pragma omp for schedule(dynamic) nowait
                    for (size_t i = 0; i < input.size(); ++i)
                    {
                        thread_result.push_back(selector(input[i]));
                    }

#pragma omp critical
                    {
                        result.insert(result.end(), thread_result.begin(), thread_result.end());
                    }
                }

                return result;
            }

            // Sequential implementation of projection with index
            template <typename R, typename F>
            std::vector<R> ProjectionIndexSequential(uint32_t count, F selector)
            {
                std::vector<R> result;
                result.reserve(count);


                for (uint32_t i = 0; i < count; ++i)
                {
                    result.push_back(selector(i));
                }

                return result;
            }

            // Parallel implementation of projection with index
            template <typename R, typename F>
            std::vector<R> ProjectionIndexParallel(uint32_t count, F selector)
            {
                std::vector<R> result;
                result.reserve(count);


#pragma omp parallel
                {
                    // Thread-local vector to avoid contention
                    std::vector<R> thread_result;
                    thread_result.reserve(count / omp_get_num_threads() + 1);

#pragma omp for schedule(dynamic) nowait
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        thread_result.push_back(selector(i));
                    }

#pragma omp critical
                    {
                        result.insert(result.end(), thread_result.begin(), thread_result.end());
                    }
                }

                return result;
            }

            // Sequential implementation of filter
            template <typename T>
            std::vector<T> FilterSequential(const std::vector<T> &input, std::function<bool(const T &)> predicate)
            {
                std::vector<T> result;


                for (const auto &item : input)
                {
                    if (predicate(item))
                    {
                        result.push_back(item);
                    }
                }

                return result;
            }

            // Parallel implementation of filter
            template <typename T>
            std::vector<T> FilterParallel(const std::vector<T> &input, std::function<bool(const T &)> predicate)
            {
                std::vector<T> result;


#pragma omp parallel
                {
                    // Thread-local vector to avoid contention
                    std::vector<T> thread_result;

#pragma omp for schedule(dynamic) nowait
                    for (size_t i = 0; i < input.size(); ++i)
                    {
                        if (predicate(input[i]))
                        {
                            thread_result.push_back(input[i]);
                        }
                    }

#pragma omp critical
                    {
                        result.insert(result.end(), thread_result.begin(), thread_result.end());
                    }
                }

                return result;
            }

            // Sequential implementation of GroupBy
            template <typename K, typename T>
            std::unordered_map<K, std::vector<T>, typename K::hash>
            GroupBySequential(const std::vector<T> &input, std::function<K(const T &)> keySelector)
            {
                std::unordered_map<K, std::vector<T>, typename K::hash> groups;


                // Sequential implementation for small inputs
                for (const auto &item : input)
                {
                    groups[keySelector(item)].push_back(item);
                }

                return groups;
            }

            // Parallel implementation of GroupBy
            template <typename K, typename T>
            std::unordered_map<K, std::vector<T>, typename K::hash>
            GroupByParallel(const std::vector<T> &input, std::function<K(const T &)> keySelector, int chunk_size)
            {
                std::unordered_map<K, std::vector<T>, typename K::hash> groups;


                // Parallel implementation for large inputs
#pragma omp parallel
                {
                    // Thread-local hash map
                    std::unordered_map<K, std::vector<T>, typename K::hash> local_groups;

#pragma omp for schedule(dynamic, chunk_size) nowait
                    for (size_t i = 0; i < input.size(); ++i)
                    {
                        local_groups[keySelector(input[i])].push_back(input[i]);
                    }

// Merge thread-local results into the shared map
#pragma omp critical
                    {
                        for (auto &entry : local_groups)
                        {
                            auto &shared_vec = groups[entry.first];
                            shared_vec.insert(shared_vec.end(),
                                              entry.second.begin(),
                                              entry.second.end());
                        }
                    }
                }

                return groups;
            }

            // Sequential implementation of GroupBy with custom hash
            template <typename K, typename T, typename Hash>
            std::unordered_map<K, std::vector<T>, Hash>
            GroupByCustomHashSequential(const std::vector<T> &input, std::function<K(const T &)> keySelector)
            {
                std::unordered_map<K, std::vector<T>, Hash> groups;


                // Sequential implementation for small inputs
                for (const auto &item : input)
                {
                    groups[keySelector(item)].push_back(item);
                }

                return groups;
            }

            // Parallel implementation of GroupBy with custom hash
            template <typename K, typename T, typename Hash>
            std::unordered_map<K, std::vector<T>, Hash>
            GroupByCustomHashParallel(const std::vector<T> &input, std::function<K(const T &)> keySelector, int chunk_size)
            {
                std::unordered_map<K, std::vector<T>, Hash> groups;


                // Parallel implementation for large inputs
#pragma omp parallel
                {
                    // Thread-local hash map
                    std::unordered_map<K, std::vector<T>, Hash> local_groups;

#pragma omp for schedule(dynamic, chunk_size) nowait
                    for (size_t i = 0; i < input.size(); ++i)
                    {
                        local_groups[keySelector(input[i])].push_back(input[i]);
                    }

// Merge thread-local results into the shared map
#pragma omp critical
                    {
                        for (auto &entry : local_groups)
                        {
                            auto &shared_vec = groups[entry.first];
                            shared_vec.insert(shared_vec.end(),
                                              entry.second.begin(),
                                              entry.second.end());
                        }
                    }
                }

                return groups;
            }

            // Sequential implementation of Aggregate to vector
            template <typename Map, typename Func, typename R>
            std::vector<R> AggregateToVectorSequential(const Map &groups, Func aggregator)
            {
                std::vector<R> results;
                results.reserve(groups.size());


                // Sequential processing for smaller maps
                for (const auto &group : groups)
                {
                    results.push_back(aggregator(group.first, group.second));
                }

                return results;
            }

            // Parallel implementation of Aggregate to vector
            template <typename Map, typename Func, typename R>
            std::vector<R> AggregateToVectorParallel(const Map &groups, Func aggregator)
            {
                std::vector<R> results;
                results.reserve(groups.size());


                // Convert map to vector for parallel processing
                std::vector<std::pair<typename Map::key_type, typename Map::mapped_type>> groups_vec;
                groups_vec.reserve(groups.size());
                for (const auto &group : groups)
                {
                    groups_vec.push_back(group);
                }

#pragma omp parallel
                {
                    std::vector<R> thread_results;

#pragma omp for nowait
                    for (size_t i = 0; i < groups_vec.size(); ++i)
                    {
                        thread_results.push_back(aggregator(groups_vec[i].first, groups_vec[i].second));
                    }

#pragma omp critical
                    {
                        results.insert(results.end(), thread_results.begin(), thread_results.end());
                    }
                }

                return results;
            }

            // Sequential implementation of Aggregate with explicit return type
            template <typename Map, typename R>
            std::vector<R> AggregateExplicitSequential(
                const Map &groups,
                std::function<R(const typename Map::key_type &, const typename Map::mapped_type &)> aggregator)
            {
                std::vector<R> results;
                results.reserve(groups.size());


                // Sequential processing for smaller maps
                for (const auto &group : groups)
                {
                    results.push_back(aggregator(group.first, group.second));
                }

                return results;
            }

            // Parallel implementation of Aggregate with explicit return type
            template <typename Map, typename R>
            std::vector<R> AggregateExplicitParallel(
                const Map &groups,
                std::function<R(const typename Map::key_type &, const typename Map::mapped_type &)> aggregator)
            {
                std::vector<R> results;
                results.reserve(groups.size());


                // Convert map to vector for parallel processing
                std::vector<std::pair<typename Map::key_type, typename Map::mapped_type>> groups_vec;
                groups_vec.reserve(groups.size());
                for (const auto &group : groups)
                {
                    groups_vec.push_back(group);
                }

#pragma omp parallel
                {
                    std::vector<R> thread_results;

#pragma omp for nowait
                    for (size_t i = 0; i < groups_vec.size(); ++i)
                    {
                        thread_results.push_back(aggregator(groups_vec[i].first, groups_vec[i].second));
                    }

#pragma omp critical
                    {
                        results.insert(results.end(), thread_results.begin(), thread_results.end());
                    }
                }

                return results;
            }

            // Sequential implementation of Aggregate for count operations
            template <typename T, typename PredicateFunctor, typename CounterT>
            CounterT AggregateCountSequential(const std::vector<T> &input, PredicateFunctor predicate)
            {
                CounterT count = 0;


                // Sequential implementation (direct, no OpenMP overhead)
                for (const auto &value : input)
                {
                    if (predicate(value))
                    {
                        ++count;
                    }
                }

                return count;
            }

            // Parallel implementation of Aggregate for count operations
            template <typename T, typename PredicateFunctor, typename CounterT>
            CounterT AggregateCountParallel(const std::vector<T> &input, PredicateFunctor predicate)
            {
                CounterT count = 0;


                // Parallel implementation with OpenMP reduction
#pragma omp parallel reduction(+ : count)
                {
#pragma omp for schedule(guided)
                    for (size_t i = 0; i < input.size(); ++i)
                    {
                        if (predicate(input[i]))
                        {
                            ++count;
                        }
                    }
                }

                return count;
            }

            // Sequential implementation of Aggregate for map operations
            template <typename K, typename V, typename R>
            std::unordered_map<K, R> AggregateMapSequential(
                const std::unordered_map<K, std::vector<V>> &groups,
                std::function<R(const std::vector<V> &)> aggregator)
            {
                std::unordered_map<K, R> result;


                // Sequential processing for smaller maps
                for (auto &group : groups)
                {
                    const K &key = group.first;
                    std::vector<V> &values = group.second;
                    result[key] = aggregator(values);
                }

                return result;
            }

            // Parallel implementation of Aggregate for map operations
            template <typename K, typename V, typename R>
            std::unordered_map<K, R> AggregateMapParallel(
                const std::unordered_map<K, std::vector<V>> &groups,
                std::function<R(const std::vector<V> &)> aggregator)
            {
                std::unordered_map<K, R> result;


                // Convert map to vector for parallel processing
                std::vector<std::pair<K, std::vector<V>>> groups_vec;
                groups_vec.reserve(groups.size());
                for (const auto &group : groups)
                {
                    groups_vec.push_back(group);
                }

                // Pre-allocate result map to avoid mutex contention
                for (const auto &group : groups)
                {
                    result.emplace(group.first, R());
                }

#pragma omp parallel
                {
#pragma omp for
                    for (size_t i = 0; i < groups_vec.size(); ++i)
                    {
                        const K &key = groups_vec[i].first;
                        const std::vector<V> &values = groups_vec[i].second;
                        R aggregated = aggregator(values);

#pragma omp critical
                        {
                            result[key] = aggregated;
                        }
                    }
                }

                return result;
            }

            // Sequential implementation for full TopK sort
            template <typename T, typename Comparator>
            std::vector<T> TopKFullSortSequential(std::vector<T> result, size_t k, Comparator comparator)
            {
                // Sequential implementation
                std::sort(result.begin(), result.end(), comparator);
                return result;
            }

            // Parallel implementation for full TopK sort
            template <typename T, typename Comparator>
            std::vector<T> TopKFullSortParallel(std::vector<T> result, size_t k, Comparator comparator)
            {
                // Parallel implementation
#pragma omp parallel
                {
#pragma omp single
                    {
                        std::sort(result.begin(), result.end(), comparator);
                    }
                }
                return result;
            }

            // Sequential implementation for partial TopK sort
            template <typename T, typename Comparator>
            std::vector<T> TopKPartialSortSequential(std::vector<T> result, size_t k, Comparator comparator)
            {
                // Sequential implementation
                std::partial_sort(result.begin(), result.begin() + k, result.end(), comparator);
                result.resize(k);
                return result;
            }

            // Parallel implementation for partial TopK sort
            template <typename T, typename Comparator>
            std::vector<T> TopKPartialSortParallel(std::vector<T> result, size_t k, Comparator comparator)
            {
                // Parallel implementation
#pragma omp parallel
                {
#pragma omp single
                    {
                        std::partial_sort(result.begin(), result.begin() + k, result.end(), comparator);
                    }
                }
                result.resize(k);
                return result;
            }

            // Sequential implementation for GetRangesFromIndex
            template <typename RangeIndex, typename R>
            std::vector<R> GetRangesFromIndexSequential(
                const RangeIndex &rangeIndex,
                BI::VID startVertex,
                BI::VID endVertex,
                const std::function<R(BI::VID, BI::VID, BI::VID)> &process)
            {
                std::vector<R> result;
                result.reserve(endVertex - startVertex);


                // Sequential processing for smaller ranges
                for (auto vid = startVertex; vid < endVertex; vid++)
                {
                    // Get range for this vertex: [start, end) from the provided range index
                    auto start = rangeIndex.offset[vid];
                    auto end = rangeIndex.offset[vid + 1];

                    // Process this range with the provided function
                    result.push_back(process(vid, start, end));
                }

                return result;
            }

            // Parallel implementation for GetRangesFromIndex
            template <typename RangeIndex, typename R>
            std::vector<R> GetRangesFromIndexParallel(
                const RangeIndex &rangeIndex,
                BI::VID startVertex,
                BI::VID endVertex,
                const std::function<R(BI::VID, BI::VID, BI::VID)> &process)
            {
                std::vector<R> result;
                result.reserve(endVertex - startVertex);


#pragma omp parallel
                {
                    std::vector<R> thread_results;
                    thread_results.reserve((endVertex - startVertex) / omp_get_num_threads());

#pragma omp for nowait
                    for (auto vid = startVertex; vid < endVertex; vid++)
                    {
                        // Get range for this vertex: [start, end) from the provided range index
                        auto start = rangeIndex.offset[vid];
                        auto end = rangeIndex.offset[vid + 1];

                        // Process this range with the provided function
                        thread_results.push_back(process(vid, start, end));
                    }

#pragma omp critical
                    {
                        result.insert(result.end(), thread_results.begin(), thread_results.end());
                    }
                }

                return result;
            }

            // Sequential implementation for Traversal
            template <typename T, typename E, typename R>
            std::vector<R> TraversalSequential(
                const std::vector<T> &vertices,
                const std::function<std::vector<E>(const T &)> &getEdges,
                const std::function<R(const T &, const E &)> &process)
            {
                std::vector<R> result;


                // Sequential implementation
                for (size_t i = 0; i < vertices.size(); ++i)
                {
                    const auto &vertex = vertices[i];
                    auto edges = getEdges(vertex);
                    for (const auto &edge : edges)
                    {
                        result.push_back(process(vertex, edge));
                    }
                }

                return result;
            }

            // Parallel implementation for Traversal
            template <typename T, typename E, typename R>
            std::vector<R> TraversalParallel(
                const std::vector<T> &vertices,
                const std::function<std::vector<E>(const T &)> &getEdges,
                const std::function<R(const T &, const E &)> &process)
            {
                std::vector<R> result;


#pragma omp parallel
                {
                    std::vector<R> thread_result;

// Use guided scheduling as each vertex may have different number of edges
#pragma omp for schedule(guided) nowait
                    for (size_t i = 0; i < vertices.size(); ++i)
                    {
                        const auto &vertex = vertices[i];
                        auto edges = getEdges(vertex);
                        for (const auto &edge : edges)
                        {
                            thread_result.push_back(process(vertex, edge));
                        }
                    }

#pragma omp critical
                    {
                        result.insert(result.end(), thread_result.begin(), thread_result.end());
                    }
                }

                return result;
            }

            /**
             * Traverses all edges from source vertices [src_begin, src_end) in a CSR graph.
             * For each source vertex, applies sourceFilter(src), then for each neighbor dst applies dstFilter(dst).
             * If both pass, applies process(src, dst).
             *
             * @tparam EdgeCSR         Graph type in CSR format
             * @tparam VertexIdType    Vertex id type
             * @tparam SrcFilterFunc   Source vertex filter function
             * @tparam DstFilterFunc   Destination vertex filter function
             * @tparam ProcessFunc     User-provided processing function (can have arbitrary args)
             * @tparam Args            Extra arguments for process (optional)
             *
             * @return Vector of R, collected from all processed edges.
             */
            template <
                typename EdgeCSR,
                typename VertexIdType,
                typename SrcFilterFunc,
                typename DstFilterFunc,
                typename ProcessFunc,
                typename... Args>
            auto TraversalEdgesSequential(
                const EdgeCSR &edge,
                VertexIdType src_begin, VertexIdType src_end,
                SrcFilterFunc sourceFilter,
                DstFilterFunc dstFilter,
                ProcessFunc process,
                Args &&...extra_args // Extra arguments to forward to process
            )
            {
                // Deduce the return type from process function with arbitrary arguments
                using ReturnType = decltype(process(
                    std::declval<VertexIdType>(),
                    std::declval<VertexIdType>(),
                    std::forward<Args>(extra_args)...));

                std::vector<ReturnType> result;
                result.reserve(src_end - src_begin); // Reserve space for efficiency

                for (VertexIdType src = src_begin; src < src_end; ++src)
                {
                    if (sourceFilter(src))
                    {
                        auto start = edge.offset[src];
                        auto end = edge.offset[src + 1];
                        for (auto i = start; i < end; ++i)
                        {
                            VertexIdType dst = edge.value[i];
                            if (dstFilter(dst))
                            {
                                // Forward all arguments to the process function
                                result.push_back(
                                    process(src, dst, std::forward<Args>(extra_args)...));
                            }
                        }
                    }
                }
                return result;
            }

            /**
             * Parallel traversal of edges in CSR graph.
             *
             * @param EdgeCSR         Graph type in CSR format
             * @param VertexIdType    Vertex id type
             * @param SrcFilterFunc   Source vertex filter function
             * @param DstFilterFunc   Destination vertex filter function
             * @param ProcessFunc     User-provided processing function (can have arbitrary args)
             * @param Args            Extra arguments for process (optional)
             * @return Vector of R, collected from all processed edges.
             */
            template <
                typename EdgeCSR,
                typename VertexIdType,
                typename SrcFilterFunc,
                typename DstFilterFunc,
                typename ProcessFunc,
                typename... Args>
            auto TraversalEdgesParallel(
                const EdgeCSR &edge,
                VertexIdType src_begin, VertexIdType src_end,
                SrcFilterFunc sourceFilter,
                DstFilterFunc dstFilter,
                ProcessFunc process,
                Args &&...extra_args // Extra arguments to forward to process
            )
            {
                // Deduce the return type from process with arbitrary arguments
                using ReturnType = decltype(process(
                    std::declval<VertexIdType>(),
                    std::declval<VertexIdType>(),
                    std::forward<Args>(extra_args)...));

                std::vector<ReturnType> result;

// Parallel region, each thread collects results locally
#pragma omp parallel
                {
                    std::vector<ReturnType> local_result;

#pragma omp for schedule(guided) nowait
                    for (VertexIdType src = src_begin; src < src_end; ++src)
                    {
                        if (sourceFilter(src))
                        {
                            auto start = edge.offset[src];
                            auto end = edge.offset[src + 1];
                            for (auto i = start; i < end; ++i)
                            {
                                VertexIdType dst = edge.value[i];
                                if (dstFilter(dst))
                                {
                                    local_result.push_back(
                                        process(src, dst, std::forward<Args>(extra_args)...));
                                }
                            }
                        }
                    }
// Merge local results to global result vector
#pragma omp critical
                    {
                        result.insert(result.end(), local_result.begin(), local_result.end());
                    }
                }
                return result;
            }

            /**
             * @brief Sequential traversal for RangeIndex, flattening one-to-many relationships.
             */
            template <typename RangeIndex, typename VertexIdType, typename ProcessFunc>
            auto TraversalExpandSequential(const RangeIndex &index, VertexIdType src_begin, VertexIdType src_end, ProcessFunc process)
            {
                // Deduce the return type from the process function
                using R = decltype(process(std::declval<VertexIdType>(), std::declval<VertexIdType>()));
                size_t total_edges = index.offset[src_end] - index.offset[src_begin];
                std::vector<R> all_results(total_edges);
                auto start = index.offset[src_begin];

                // Simple sequential nested loop
                for (VertexIdType src = src_begin; src < src_end; ++src)
                {
                    for (VertexIdType dst = index.offset[src]; dst < index.offset[src + 1]; ++dst)
                    {
                        all_results[dst - start] = process(src, dst);
                    }
                }
                return all_results;
            }

            /**
             * @brief Parallel traversal for RangeIndex
             */
            template <typename RangeIndex, typename VertexIdType, typename ProcessFunc>
            auto TraversalExpandParallel(const RangeIndex &index, VertexIdType src_begin, VertexIdType src_end, ProcessFunc process)
            {

                // Deduce the return type from the process function
                using R = decltype(process(std::declval<VertexIdType>(), std::declval<VertexIdType>()));
                size_t total_edges = index.offset[src_end] - index.offset[src_begin];
                std::vector<R> all_results(total_edges);
                auto start = index.offset[src_begin];

// Parallel region where each thread has its own local result vector
#pragma omp parallel
                {
// The outer loop over source vertices is parallelized
#pragma omp for schedule(guided) nowait
                    for (VertexIdType src = src_begin; src < src_end; ++src)
                    {
                        for (VertexIdType dst = index.offset[src]; dst < index.offset[src + 1]; ++dst)
                        {
                            all_results[dst - start] = process(src, dst);
                        }
                    }
                }
                return all_results;
            }

            /**
             * @brief Sequentially traverses a RangeIndex, processing the destination range for each source vertex.
             */
            template <typename RangeIndex, typename VertexIdType, typename ProcessFunc>
            auto TraversalRangeSequential(const RangeIndex &index, VertexIdType src_begin, VertexIdType src_end, ProcessFunc process)
            {
                // Deduce the return type from the process function
                using R = decltype(process(std::declval<VertexIdType>(), std::declval<VertexIdType>(), std::declval<VertexIdType>()));
                size_t total_edges = src_end - src_begin;
                std::vector<R> all_results(total_edges);

                // Loop over each source vertex in the given range
                for (VertexIdType src = src_begin; src < src_end; ++src)
                {
                    VertexIdType dst_begin = index.offset[src];
                    VertexIdType dst_end = index.offset[src + 1];

                    // Process the entire destination range for the current source
                    all_results[src - src_begin] = process(src, dst_begin, dst_end);
                }
                return all_results;
            }

            /**
             * @brief Parallel traversal for RangeIndex, processing the destination range for each source vertex.
             */
            template <typename RangeIndex, typename VertexIdType, typename ProcessFunc>
            auto TraversalRangeParallel(const RangeIndex &index, VertexIdType src_begin, VertexIdType src_end, ProcessFunc process)
            {

                // Deduce the return type from the process function
                using R = decltype(process(std::declval<VertexIdType>(), std::declval<VertexIdType>(), std::declval<VertexIdType>()));
                size_t total_edges = src_end - src_begin;
                std::vector<R> all_results(total_edges);

// The outer loop over source vertices is parallelized
#pragma omp parallel for schedule(guided)
                for (VertexIdType src = src_begin; src < src_end; ++src)
                {
                    VertexIdType dst_begin = index.offset[src];
                    VertexIdType dst_end = index.offset[src + 1];

                    // Process the entire destination range for the current source
                    all_results[src - src_begin] = process(src, dst_begin, dst_end);
                }
                return all_results;
            }

            /**
             * @brief Sequential traversal for EdgeCSR, counting the number of edges for each source vertex.
             */
            template <
                typename EdgeCSR,
                typename VertexIdType,
                typename SrcFilterFunc,
                typename DstFilterFunc>
            std::vector<uint32_t>
            TraversalCountSequential(
                const EdgeCSR &edge,
                VertexIdType src_begin, VertexIdType src_end,
                SrcFilterFunc sourceFilter,
                DstFilterFunc dstFilter)
            {
                const auto nsrc = static_cast<size_t>(src_end - src_begin);
                std::vector<uint32_t> counts(nsrc, 0);

                for (VertexIdType src = src_begin; src < src_end; ++src)
                {
                    if (!sourceFilter(src))
                        continue;

                    auto begin = edge.offset[src];
                    auto end = edge.offset[src + 1];
                    uint32_t c = 0;
                    for (auto e = begin; e < end; ++e)
                    {
                        auto dst = edge.value[e];
                        if (dstFilter(dst))
                            ++c;
                    }
                    counts[static_cast<size_t>(src - src_begin)] = c;
                }
                return counts;
            }

            /**
             * @brief Parallel traversal for EdgeCSR, counting the number of edges for each source vertex.
             */
            template <
                typename EdgeCSR,
                typename VertexIdType,
                typename SrcFilterFunc,
                typename DstFilterFunc>
            std::vector<uint32_t>
            TraversalCountParallel(
                const EdgeCSR &edge,
                VertexIdType src_begin, VertexIdType src_end,
                SrcFilterFunc sourceFilter,
                DstFilterFunc dstFilter)
            {
                const auto nsrc = static_cast<size_t>(src_end - src_begin);
                std::vector<uint32_t> counts(nsrc, 0);

#pragma omp parallel for schedule(guided)
                for (int64_t s = static_cast<int64_t>(src_begin);
                     s < static_cast<int64_t>(src_end); ++s)
                {
                    if (!sourceFilter(static_cast<VertexIdType>(s)))
                        continue;

                    auto begin = edge.offset[s];
                    auto end = edge.offset[s + 1];
                    uint32_t c = 0;
                    for (auto e = begin; e < end; ++e)
                    {
                        auto dst = edge.value[e];
                        if (dstFilter(dst))
                            ++c;
                    }
                    counts[static_cast<size_t>(s - src_begin)] = c;
                }
                return counts;
            }

        } // namespace detail

    } // namespace CPU
} // namespace GLAP
