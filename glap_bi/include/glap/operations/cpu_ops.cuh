#pragma once

/* Operations - CPU */

#include "cpu_detail.cuh"

namespace GLAP
{
    namespace CPU
    {

        template <typename T, typename R>
        std::vector<R> Projection(const std::vector<T> &input, std::function<R(const T &)> selector)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_projection > 0 && input.size() > cfg.threshold_projection;

            if (use_parallel)
            {
                return detail::ProjectionParallel(input, selector);
            }
            else
            {
                return detail::ProjectionSequential(input, selector);
            }
        }

        // Projection with index
        template <typename R, typename F>
        std::vector<R> Projection(uint32_t count, F selector)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_projection > 0 && count > cfg.threshold_projection;

            if (use_parallel)
            {
                return detail::ProjectionIndexParallel<R, F>(count, selector);
            }
            else
            {
                return detail::ProjectionIndexSequential<R, F>(count, selector);
            }
        }

        // Filter
        template <typename T>
        std::vector<T> Filter(const std::vector<T> &input, std::function<bool(const T &)> predicate)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_filter > 0 && input.size() > cfg.threshold_filter;

            if (use_parallel)
            {
                return detail::FilterParallel(input, predicate);
            }
            else
            {
                return detail::FilterSequential(input, predicate);
            }
        }

        // Group by
        template <typename K, typename T>
        std::unordered_map<K, std::vector<T>, typename K::hash>
        GroupBy(const std::vector<T> &input, std::function<K(const T &)> keySelector)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_groupby > 0 && input.size() > cfg.threshold_groupby;

            if (use_parallel)
            {
                const int chunk_size = cfg.dynamic_threads ? cfg.parallel_chunk_size : input.size() / omp_get_max_threads() + 1;
                return detail::GroupByParallel<K, T>(input, keySelector, chunk_size);
            }
            else
            {
                return detail::GroupBySequential<K, T>(input, keySelector);
            }
        }

        // Group by with custom hash (for basic types like int, VID, etc.)
        template <typename K, typename T, typename Hash>
        std::unordered_map<K, std::vector<T>, Hash>
        GroupBy(const std::vector<T> &input, std::function<K(const T &)> keySelector)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_groupby > 0 && input.size() > cfg.threshold_groupby;

            if (use_parallel)
            {
                const int chunk_size = cfg.dynamic_threads ? cfg.parallel_chunk_size : input.size() / omp_get_max_threads() + 1;
                return detail::GroupByCustomHashParallel<K, T, Hash>(input, keySelector, chunk_size);
            }
            else
            {
                return detail::GroupByCustomHashSequential<K, T, Hash>(input, keySelector);
            }
        }

        // Aggregate to vector
        template <typename Map, typename Func>
        auto Aggregate(const Map &groups, Func aggregator)
            -> std::vector<decltype(aggregator(std::declval<typename Map::key_type>(), std::declval<typename Map::mapped_type>()))>
        {
            using R = decltype(aggregator(std::declval<typename Map::key_type>(), std::declval<typename Map::mapped_type>()));

            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_aggregate > 0 && groups.size() > cfg.threshold_aggregate;

            if (use_parallel)
            {
                return detail::AggregateToVectorParallel<Map, Func, R>(groups, aggregator);
            }
            else
            {
                return detail::AggregateToVectorSequential<Map, Func, R>(groups, aggregator);
            }
        }

        // Aggregate to vector with explicit return type (for use with custom hash maps)
        template <typename Map, typename R>
        std::vector<R> Aggregate(const Map &groups, std::function<R(const typename Map::key_type &, const typename Map::mapped_type &)> aggregator)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_aggregate > 0 && groups.size() > cfg.threshold_aggregate;

            if (use_parallel)
            {
                return detail::AggregateExplicitParallel<Map, R>(groups, aggregator);
            }
            else
            {
                return detail::AggregateExplicitSequential<Map, R>(groups, aggregator);
            }
        }

        // Aggregate overload for global counting operations
        // Performs a global count/reduce on a host array without grouping
        // Returns the number of elements that satisfy the predicate
        // CounterT: Type of counter (uint32_t for smaller counts, uint64_t for large counts)
        template <typename T, typename PredicateFunctor, typename CounterT = uint64_t>
        CounterT Aggregate(const std::vector<T> &input, PredicateFunctor predicate)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_aggregate > 0 && input.size() > cfg.threshold_aggregate;

            if (use_parallel)
            {
                return detail::AggregateCountParallel<T, PredicateFunctor, CounterT>(input, predicate);
            }
            else
            {
                return detail::AggregateCountSequential<T, PredicateFunctor, CounterT>(input, predicate);
            }
        }

        // Aggregate
        template <typename K, typename V, typename R>
        std::unordered_map<K, R> Aggregate(const std::unordered_map<K, std::vector<V>> &groups, std::function<R(const std::vector<V> &)> aggregator)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_aggregate > 0 && groups.size() > cfg.threshold_aggregate;

            if (use_parallel)
            {
                return detail::AggregateMapParallel<K, V, R>(groups, aggregator);
            }
            else
            {
                return detail::AggregateMapSequential<K, V, R>(groups, aggregator);
            }
        }

        // TopK
        template <typename T, typename Comparator = std::less<T>>
        std::vector<T> TopK(const std::vector<T> &input, size_t k, Comparator comparator = Comparator())
        {
            if (input.empty() || k == 0)
                return {};

            std::vector<T> result = input;

            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_topk > 0 && result.size() > cfg.threshold_topk;

            if (k >= result.size())
            {
                // Full sort needed
                return use_parallel ? detail::TopKFullSortParallel(result, k, comparator) : detail::TopKFullSortSequential(result, k, comparator);
            }
            else
            {
                // Partial sort needed
                return use_parallel ? detail::TopKPartialSortParallel(result, k, comparator) : detail::TopKPartialSortSequential(result, k, comparator);
            }
        }

        // Generic traversal for any type of range index
        // This allows traversal over any data structure that provides offset access pattern
        // Used for traversing from one vertex type to a range of connected vertices
        template <typename RangeIndex, typename R>
        std::vector<R> GetRangesFromIndex(const RangeIndex &rangeIndex,
                                          BI::VID startVertex,
                                          BI::VID endVertex,
                                          const std::function<R(BI::VID, BI::VID, BI::VID)> &process)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_traversal > 0 && (endVertex - startVertex) > cfg.threshold_traversal;

            if (use_parallel)
            {
                return detail::GetRangesFromIndexParallel<RangeIndex, R>(rangeIndex, startVertex, endVertex, process);
            }
            else
            {
                return detail::GetRangesFromIndexSequential<RangeIndex, R>(rangeIndex, startVertex, endVertex, process);
            }
        }

        // Get adjacent range from a RangeIndex for a specific vertex
        // Returns the range [start, end) of connected elements for the given vertex
        template <typename RangeIndex>
        inline std::pair<BI::VID, BI::VID> GetRangeFromIndex(const RangeIndex &rangeIndex, BI::VID vertex)
        {
            return {rangeIndex.offset[vertex], rangeIndex.offset[vertex + 1]};
        }

        // Get custom range from a RangeIndex for a specific offset range
        // Returns the range [start, end) of connected elements for the given offset range
        template <typename RangeIndex>
        inline std::pair<BI::VID, BI::VID> GetCustomRangeFromIndex(const RangeIndex &rangeIndex, BI::VID startOffset, BI::VID endOffset)
        {
            return {rangeIndex.offset[startOffset], rangeIndex.offset[endOffset]};
        }

        // Generic Traversal
        template <typename T, typename E, typename R>
        std::vector<R> Traversal(const std::vector<T> &vertices,
                                 const std::function<std::vector<E>(const T &)> &getEdges,
                                 const std::function<R(const T &, const E &)> &process)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_traversal > 0 && vertices.size() > cfg.threshold_traversal;

            if (use_parallel)
            {
                return detail::TraversalParallel<T, E, R>(vertices, getEdges, process);
            }
            else
            {
                return detail::TraversalSequential<T, E, R>(vertices, getEdges, process);
            }
        }

        /**
         * Generic traversal of edges in a CSR-like graph, with both sequential and parallel execution.
         * Users pass source/target filters and a process function. Properties (such as dates) should
         * be captured in user lambdas, not as explicit parameters.
         *
         * @param edge          The CSR graph structure.
         * @param src_begin     Index of first source vertex.
         * @param src_end       One-past-last source vertex.
         * @param sourceFilter  Callable: bool(VertexIdType src)
         * @param dstFilter     Callable: bool(VertexIdType dst)
         * @param process       Callable: ReturnType(VertexIdType src, VertexIdType dst)
         * @return std::vector<ReturnType> All processed results.
         */
        template <
            typename EdgeCSR,
            typename SrcFilterFunc,
            typename DstFilterFunc,
            typename ProcessFunc,
            typename... Args>
        auto TraversalEdges(
            const EdgeCSR &edge,
            uint32_t src_begin, uint32_t src_end,
            SrcFilterFunc sourceFilter,
            DstFilterFunc dstFilter,
            ProcessFunc process,
            size_t dataset_size,
            Args &&...extra_args)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_traversal > 0 && dataset_size > cfg.threshold_traversal;

            if (use_parallel)
            {
                return detail::TraversalEdgesParallel<EdgeCSR, uint32_t, SrcFilterFunc, DstFilterFunc, ProcessFunc, Args...>(
                    edge, src_begin, src_end, sourceFilter, dstFilter, process, std::forward<Args>(extra_args)...);
            }
            else
            {
                return detail::TraversalEdgesSequential<EdgeCSR, uint32_t, SrcFilterFunc, DstFilterFunc, ProcessFunc, Args...>(
                    edge, src_begin, src_end, sourceFilter, dstFilter, process, std::forward<Args>(extra_args)...);
            }
        }

        /**
         * @brief Traverses a RangeIndex, applying a process function to each source-destination
         * pair and collecting the results into a flat vector. Automatically chooses between
         * sequential and parallel execution based on configuration and workload size.
         *
         * @param index The RangeIndex data structure to traverse.
         * @param src_begin The starting source vertex ID.
         * @param src_end The ending source vertex ID (exclusive).
         * @param process A function that takes (uint32_t src, uint32_t dst) and returns a result.
         */
        template <typename RangeIndex, typename ProcessFunc>
        auto TraversalExpand(const RangeIndex &index, uint32_t src_begin, uint32_t src_end, ProcessFunc process)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_traversal > 0 && (src_end - src_begin) > cfg.threshold_traversal;

            if (use_parallel)
            {
                return detail::TraversalExpandParallel(index, src_begin, src_end, process);
            }
            else
            {
                return detail::TraversalExpandSequential(index, src_begin, src_end, process);
            }
        }

        /**
         * @brief Traverses a RangeIndex, applying a process function to each source
         * and its corresponding range of destinations. Automatically chooses between
         * sequential and parallel execution based on configuration and workload size.
         *
         * @param index The RangeIndex data structure to traverse.
         * @param src_begin The starting source vertex ID.
         * @param src_end The ending source vertex ID (exclusive).
         * @param process A function or lambda that takes (uint32_t src, uint32_t dst_begin, uint32_t dst_end).
         */
        template <typename RangeIndex, typename ProcessFunc>
        auto TraversalRange(const RangeIndex &index, uint32_t src_begin, uint32_t src_end, ProcessFunc process)
        {
            // Early decision on sequential vs parallel execution
            bool use_parallel = cfg.cpu_parallel && cfg.threshold_traversal > 0 && (src_end - src_begin) > cfg.threshold_traversal;

            if (use_parallel)
            {
                return detail::TraversalRangeParallel(index, src_begin, src_end, process);
            }
            else
            {
                return detail::TraversalRangeSequential(index, src_begin, src_end, process);
            }
        }

        /**
         * @brief Count filtered neighbors for each source in [src_begin, src_end).
         *
         * @tparam EdgeCSR       CSR-like graph type (has offset[] and value[])
         * @tparam SrcFilterFunc Callable: bool(uint32_t src)
         * @tparam DstFilterFunc Callable: bool(uint32_t dst)
         *
         * @param edge          CSR graph
         * @param src_begin     first source vertex (inclusive)
         * @param src_end       one-past-last source vertex (exclusive)
         * @param sourceFilter  filter on source vertex
         * @param dstFilter     filter on destination vertex
         * @param dataset_size  total work estimate used for early parallel decision
         *
         * @return std::vector<uint32_t> counts aligned with sources
         */
        template <
            typename EdgeCSR,
            typename SrcFilterFunc,
            typename DstFilterFunc>
        std::vector<uint32_t>
        TraversalCount(
            const EdgeCSR &edge,
            uint32_t src_begin, uint32_t src_end,
            SrcFilterFunc sourceFilter,
            DstFilterFunc dstFilter,
            size_t dataset_size)
        {
            const bool use_parallel =
                cfg.cpu_parallel &&
                cfg.threshold_traversal > 0 &&
                dataset_size > cfg.threshold_traversal;

            if (use_parallel)
            {
                return detail::TraversalCountParallel<EdgeCSR, uint32_t, SrcFilterFunc, DstFilterFunc>(
                    edge, src_begin, src_end, sourceFilter, dstFilter);
            }
            else
            {
                return detail::TraversalCountSequential<EdgeCSR, uint32_t, SrcFilterFunc, DstFilterFunc>(
                    edge, src_begin, src_end, sourceFilter, dstFilter);
            }
        }
    }
}
