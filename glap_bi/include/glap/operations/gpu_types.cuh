#pragma once

/* Operations - GPU */
namespace GLAP
{
    // GPU Operations
    namespace GPU
    {

        /////////////////// Predicate ///////////////////

        // Basic predicate wrapper for lambdas and functors
        template <typename Func>
        struct PredicateWrapper
        {
            Func func;

            __host__ __device__
            PredicateWrapper(Func f) : func(f) {}

            template <typename T>
            __device__ bool operator()(const T &obj) const
            {
                return func(obj);
            }
        };

        // Combinator: logical AND of two predicate functors
        template <typename P1, typename P2>
        struct AndCombinator
        {
            P1 p1;
            P2 p2;

            __host__ __device__
            AndCombinator(P1 a, P2 b) : p1(a), p2(b) {}

            template <typename T>
            __device__ bool operator()(const T &obj) const
            {
                return p1(obj) && p2(obj);
            }
        };

        // Combinator: logical OR of two predicate functors
        template <typename P1, typename P2>
        struct OrCombinator
        {
            P1 p1;
            P2 p2;

            __host__ __device__
            OrCombinator(P1 a, P2 b) : p1(a), p2(b) {}

            template <typename T>
            __device__ bool operator()(const T &obj) const
            {
                return p1(obj) || p2(obj);
            }
        };

        // Combinator: logical NOT
        template <typename P>
        struct NotCombinator
        {
            P predicate;

            __host__ __device__
            NotCombinator(P p) : predicate(p) {}

            template <typename T>
            __device__ bool operator()(const T &obj) const
            {
                return !predicate(obj);
            }
        };

        // Helper to create a predicate wrapper from a lambda or functor
        template <typename Func>
        auto makePredicate(Func f)
        {
            return PredicateWrapper<Func>(f);
        }

        // Helper to combine two predicates with AND
        template <typename P1, typename P2>
        auto combineAnd(P1 a, P2 b)
        {
            return makePredicate(AndCombinator<P1, P2>(a, b));
        }

        // Helper to combine two predicates with OR
        template <typename P1, typename P2>
        auto combineOr(P1 a, P2 b)
        {
            return makePredicate(OrCombinator<P1, P2>(a, b));
        }

        // Helper for NOT operation
        template <typename P>
        auto combineNot(P p)
        {
            return makePredicate(NotCombinator<P>(p));
        }

        /////////////////// Selector ///////////////////

        // Basic selector wrapper for lambdas and functors
        template <typename Func>
        struct SelectorWrapper
        {
            Func func;

            __host__ __device__
            SelectorWrapper(Func f) : func(f) {}

            template <typename T, typename R = decltype(std::declval<Func>()(std::declval<T>()))>
            __device__ R operator()(const T &obj) const
            {
                return func(obj);
            }
        };

        // Helper to create a selector wrapper from a lambda or functor
        template <typename Func>
        auto makeSelector(Func f)
        {
            return SelectorWrapper<Func>(f);
        }

        /////////////////// Aggregator ///////////////////

        // Basic aggregator wrapper for lambdas and functors
        template <typename Func>
        struct AggregatorWrapper
        {
            Func func;

            __host__ __device__
            AggregatorWrapper(Func f) : func(f) {}

            template <typename K, typename V, typename R = decltype(std::declval<Func>()(std::declval<K>(), std::declval<V *>(), std::declval<uint32_t>()))>
            __device__ R operator()(const K &key, const V *values, uint32_t size) const
            {
                return func(key, values, size);
            }
        };

        // Helper to create an aggregator wrapper from a lambda or functor
        // values is a const pointer (const V*)
        template <typename Func>
        auto makeAggregator(Func f)
        {
            return AggregatorWrapper<Func>(f);
        }

        /////////////////// Existing Interfaces ///////////////////

        template <typename K, typename V>
        struct GroupResult
        {
            DeviceVector<K> keys;          // Keys for each group
            DeviceVector<V> values;        // Flat array of all values
            DeviceVector<uint32_t> starts; // Starting position of each group in values
            DeviceVector<uint32_t> sizes;  // Size of each group
            uint32_t *groupCount;          // Number of groups = *(groupCount) = groupCount[0]
            bool sharedValues;             // Whether values are shared memory or not

            GroupResult(cudaStream_t stream = 0) : groupCount(nullptr), sharedValues(false)
            {
                HostMemPool::Instance().malloc((void **)&groupCount, sizeof(uint32_t));
                *groupCount = 0;
            }

            GroupResult(uint32_t numGroups, uint32_t numValues, cudaStream_t stream = 0) : groupCount(nullptr)
            {
                HostMemPool::Instance().malloc((void **)&groupCount, sizeof(uint32_t));
                *groupCount = numGroups;
                keys.allocate(numGroups, stream);
                values.allocate(numValues, stream);
                starts.allocate(numGroups, stream);
                sizes.allocate(numGroups, stream);
                sharedValues = false;
            }

            void free(cudaStream_t stream = 0)
            {
                keys.free(stream);
                if (!sharedValues)
                {
                    values.free(stream);
                }
                starts.free(stream);
                sizes.free(stream);
                // groupCount = 0;
                HostMemPool::Instance().free(groupCount, sizeof(uint32_t));
                groupCount = nullptr;
            }
        };

    } // namespace GPU
} // namespace GLAP
