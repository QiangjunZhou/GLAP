#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI1
{
    using BI::DateTime;
    using BI::Year;

    using BI::formatDateTime;
    using BI::readCSVFile;
    using BI::stoDateTime;

    // Param - datetime:DATETIME(2010-06-11T09:21:46.000+00:00)
    struct Param
    {
        DateTime datetime;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-1" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            auto datetime = stoDateTime(fields[0]);
            params.emplace_back(Param{datetime});
            return true;
        };
        if (!readCSVFile(filename, processLine, 1))
        {
            printf("Error: failed to parse parameters\n");
            return false;
        }
#ifdef DEBUG_PRINT_PARAMS
        printf("Number of [params](%s): %lu\n", csv_name.c_str(), params.size());
#endif
        return true;
    }

    inline void printParam(uint32_t pi, const Param &param)
    {
        printf("%d-Parameter: %s\n", pi, formatDateTime(param.datetime).c_str());
    }

} // namespace BI1

/* Main function */
namespace BI1
{
    typedef enum
    {
        SHORT = 0,
        ONE_LINER = 1,
        TWEET = 2,
        LONG = 3
    } LengthCategory;

    struct Result
    {
        Year year;
        bool isComment;
        LengthCategory lengthCategory;
        uint64_t messageCount;
        float averageMessageLength;
        uint64_t sumMessageLength;
        float percentageOfMessages;

        /* operator< for sorting by
         * year ↓
         * isComment ↑ (False < True)
         * lengthCategory ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (year != other.year)
                return year > other.year;
            else if (isComment != other.isComment)
                return !isComment;
            else
                return lengthCategory < other.lengthCategory;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            // printf("\t%lu %u\n", result.person1Id, result.totalWeight);
            printf("\t%d,%s,%d,%lu,%.5f,%lu,%.5f\n",
                   result.year,
                   result.isComment ? "True" : "False",
                   result.lengthCategory,
                   result.messageCount,
                   result.averageMessageLength,
                   result.sumMessageLength,
                   result.percentageOfMessages);
        }
        printf("\n");
    }

    /*
     * Given a length of a message, split it into four categories: short, one-liner, tweet, and long
     * 0: 0 ≤ length < 40 (short) 1: 40 ≤ length < 80 (one liner) 2: 80 ≤ length < 160 (tweet) 3: 160 ≤ length (long)
     */
    LengthCategory inline __host__ __device__ getLengthCategory(uint32_t length)
    {
        if (length < 40)
            return SHORT;
        else if (length < 80)
            return ONE_LINER;
        else if (length < 160)
            return TWEET;
        else
            return LONG;
    }

    /* BI1: Posting summary
     * description:
     * Given a $datetime, find all Messages created before that moment.
     * Group them by a 3-level grouping:
     *
     *  1. by year of creation
     *  2. for each year, group into Message types: is Comment or not
     *  3. for each year-type group, split into four groups based on length of their content
     *   • 0: 0 ≤ length < 40 (short)
     *   • 1: 40 ≤ length < 80 (one liner)
     *   • 2: 80 ≤ length < 160 (tweet)
     *   • 3: 160 ≤ length (long)
     *
     */

} // namespace BI1

namespace BI1
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // Msg structure to represent both Post and Comment
    struct Message
    {
        DateTime creationDate;
        uint32_t length;
        bool isComment;

        __host__ __device__ Message() : creationDate(0), length(0), isComment(false) {}

        __host__ __device__ Message(DateTime date, uint32_t len, bool comment)
            : creationDate(date), length(len), isComment(comment) {}
    };

    // Composite key for the 3-level grouping
    struct MessageGroupKey
    {
        Year year;
        bool isComment;
        LengthCategory lengthCategory;

        // Define equality operator for unordered_map
        __host__ __device__ bool operator==(const MessageGroupKey &other) const
        {
            return year == other.year &&
                   isComment == other.isComment &&
                   lengthCategory == other.lengthCategory;
        }

        __device__ bool operator!=(const MessageGroupKey &other) const
        {
            return year != other.year ||
                   isComment != other.isComment ||
                   lengthCategory != other.lengthCategory;
        }

        __device__ bool operator<(const MessageGroupKey &other) const
        {
            if (year != other.year)
                return year > other.year;
            else if (isComment != other.isComment)
                return !isComment;
            else
                return lengthCategory < other.lengthCategory;
        }

        // Define hash function for unordered_map
        struct hash
        {
            __host__ __device__ size_t operator()(const MessageGroupKey &key) const
            {
                return (static_cast<size_t>(key.year) << 32) |
                       (static_cast<size_t>(key.isComment) << 16) |
                       static_cast<size_t>(key.lengthCategory);
            }
        };
    };

    // GPU key selector for GroupBy
    struct GpuGroupKeySelector
    {
        __device__ MessageGroupKey operator()(const Message &m) const
        {
            MessageGroupKey key;
            key.year = extractYear(m.creationDate);
            key.isComment = m.isComment;
            key.lengthCategory = getLengthCategory(m.length);
            return key;
        }
    };

    // GPU aggregator: one Result per group
    struct GpuMessageAggregator
    {
        uint64_t totalMessages; // denominator for percentage

        __device__ Result operator()(const MessageGroupKey &key,
                                     const Message *groupValues,
                                     uint32_t size) const
        {
            uint64_t sumLen = 0;
            for (uint32_t i = 0; i < size; ++i)
            {
                sumLen += groupValues[i].length;
            }

            uint64_t count = static_cast<uint64_t>(size);
            float avgLen = (count > 0)
                               ? static_cast<float>(sumLen) / static_cast<float>(count)
                               : 0.0f;
            float perc = (totalMessages > 0)
                             ? static_cast<float>(count) / static_cast<float>(totalMessages)
                             : 0.0f;

            Result r;
            r.year = key.year;
            r.isComment = key.isComment;
            r.lengthCategory = key.lengthCategory;
            r.messageCount = count;
            r.averageMessageLength = avgLen;
            r.sumMessageLength = sumLen;
            r.percentageOfMessages = perc;
            return r;
        }
    };

    struct GPUPipelineContext
    {
        DeviceVector<Message> allMessages;
        std::vector<Message> hostMessages;
        GPU::StagingHandle staging;
        size_t stagedBytes = 0;
        uint32_t totalMessages = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto postNum = graph.postNum;
            const auto cmtNum = graph.commentNum;

            totalMessages = postNum + cmtNum;

            hostMessages.clear();
            hostMessages.reserve(totalMessages);

            for (VID p = 0; p < postNum; ++p)
            {
                hostMessages.emplace_back(graph.post.creationDate[p], graph.post.length[p], false);
            }
            for (VID c = 0; c < cmtNum; ++c)
            {
                hostMessages.emplace_back(graph.comment.creationDate[c], graph.comment.length[c], true);
            }

            stagedBytes = hostMessages.size() * sizeof(Message);

            staging.begin(stageStream, stagedBytes);
            allMessages.copyFromHost(hostMessages, stageStream);
            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            allMessages.free(stream);
            staging.release(stream);
            stagedBytes = 0;
            totalMessages = 0;
            hostMessages.clear();
            hostMessages.shrink_to_fit();
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<Message> beforeDatetime;
        DeviceVector<Message> nonZeroLength;
        DeviceVector<Result> aggBuf;

        void release(cudaStream_t stream = 0)
        {
            beforeDatetime.free(stream);
            nonZeroLength.free(stream);
            aggBuf.free(stream);
        }
    };

    struct Runtime
    {
        std::unique_ptr<GPU::StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        std::vector<Message> filteredBefore;
        std::vector<Message> nonZero;
        std::vector<Result> materialized;
        std::vector<Result> results;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        const auto totalMessages = static_cast<size_t>(graph.postNum + graph.commentNum);
        auto &asyncMemPool = GPU::AsyncMemPool::Instance();
        auto &hostMemPool = GPU::HostMemPool::Instance();

        if (cfg.pool_optimization)
        {
            const size_t coarse_in = totalMessages * sizeof(Message);
            const size_t coarse_peak = coarse_in * 3;
            asyncMemPool.autoTunePoolThreshold(coarse_peak, coarse_in);
            hostMemPool.useCustomPool(0);
        }

        runtime.streams = std::make_unique<GPU::StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;
        runtime.gpuStage.launch(graph, stageStream);
    }

    inline void releaseRuntime(Runtime &runtime)
    {
        if (runtime.streams == nullptr)
        {
            return;
        }

        auto defaultHandle = runtime.streams->at(0);
        auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;
        runtime.gpuBuf.release(defaultStream);
        runtime.gpuStage.release(stageStream);
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &postNum = graph.postNum;
        auto &cmtNum = graph.commentNum;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto defaultEvent = defaultHandle.event;
        auto &filteredBefore = runtime.filteredBefore;
        auto &nonZero = runtime.nonZero;
        auto &materialized = runtime.materialized;
        auto &results = runtime.results;
        auto &gpuBuf = runtime.gpuBuf;
        auto &gpuStage = runtime.gpuStage;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            DateTime datetime = param.datetime;

            std::vector<OperationType> plan = {
                OperationType::Filter,
                OperationType::Filter,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            attachStagingProbe(infos[0], gpuStage.staging, gpuStage.stagedBytes,
                               static_cast<double>(cfg.copy_speed), defaultStream);
            infos[4] = infos[0];

            PipelineSpec frontPart{{0, 1, 2, 3}, static_cast<size_t>(postNum + cmtNum) * sizeof(Message), DataComplexity::Simple};
            PipelineSpec tailPart{{4}, static_cast<size_t>(postNum + cmtNum) * sizeof(Result), DataComplexity::Simple};

            DynamicScheduler dynSched(scheduler, plan, infos, {frontPart, tailPart});

            auto s_front = dynSched.decideNext();

            materialized.clear();

            if (s_front.backend == Backend::GPU)
            {
                if (s_front.waitBeforeExecute && s_front.waitFn)
                    s_front.waitFn();

                // Ensure the staged message buffer is visible on the execution stream
                // before the first GPU filter consumes it
                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                cudaStream_t stream = defaultStream;

                GPU::Filter(gpuStage.allMessages, [datetime] __device__(const Message &m)
                            { return m.creationDate < datetime; }, gpuBuf.beforeDatetime, stream, defaultEvent);

                // Ensure size() is valid
                cudaEventSynchronize(defaultEvent);

                uint64_t totalMessagesBefore = static_cast<uint64_t>(gpuBuf.beforeDatetime.size());

                if (totalMessagesBefore > 0)
                {
                    GPU::Filter(gpuBuf.beforeDatetime, [] __device__(const Message &m)
                                { return m.length > 0u; }, gpuBuf.nonZeroLength, stream, defaultEvent);

                    cudaEventSynchronize(defaultEvent);

                    if (gpuBuf.nonZeroLength.size() > 0)
                    {
                        auto groups = GPU::GroupBy<MessageGroupKey, Message>(
                            gpuBuf.nonZeroLength,
                            GpuGroupKeySelector{},
                            stream);

                        gpuBuf.aggBuf.free(stream);
                        gpuBuf.aggBuf = GPU::Aggregate<MessageGroupKey, Message, Result>(
                            groups,
                            GpuMessageAggregator{totalMessagesBefore},
                            stream);

                        gpuBuf.aggBuf.copyToHost(materialized, stream);
                        cudaStreamSynchronize(stream);

                        groups.free(stream);
                    }
                }
            }
            else
            {
                filteredBefore =
                    CPU::Filter<Message>(
                        gpuStage.hostMessages,
                        [datetime](const Message &m)
                        { return m.creationDate < datetime; });

                uint64_t totalMessagesBefore = static_cast<uint64_t>(filteredBefore.size());

                nonZero =
                    CPU::Filter<Message>(
                        filteredBefore,
                        [](const Message &m)
                        { return m.length > 0u; });

                if (!nonZero.empty())
                {
                    auto groups =
                        CPU::GroupBy<MessageGroupKey, Message>(
                            nonZero,
                            [](const Message &m)
                            {
                                MessageGroupKey key;
                                key.year = BI::year(m.creationDate);
                                key.isComment = m.isComment;
                                key.lengthCategory = getLengthCategory(m.length);
                                return key;
                            });

                    materialized =
                        CPU::Aggregate<decltype(groups)>(
                            groups,
                            [totalMessagesBefore](const MessageGroupKey &key,
                                                  const std::vector<Message> &group) -> Result
                            {
                                uint64_t sumLen = 0;
                                for (const auto &msg : group)
                                {
                                    sumLen += msg.length;
                                }

                                uint64_t count = static_cast<uint64_t>(group.size());
                                float avgLen = (count > 0)
                                                   ? static_cast<float>(sumLen) / static_cast<float>(count)
                                                   : 0.0f;
                                float perc = (totalMessagesBefore > 0)
                                                 ? static_cast<float>(count) / static_cast<float>(totalMessagesBefore)
                                                 : 0.0f;

                                Result r;
                                r.year = key.year;
                                r.isComment = key.isComment;
                                r.lengthCategory = key.lengthCategory;
                                r.messageCount = count;
                                r.averageMessageLength = avgLen;
                                r.sumMessageLength = sumLen;
                                r.percentageOfMessages = perc;
                                return r;
                            });
                }
            }

            dynSched.commit(s_front, materialized.size() * sizeof(Result));

            auto s_tail = dynSched.decideNext();
            Backend tkBackend = s_tail.backend;

            if (materialized.empty())
            {
                results.clear();
            }
            else if (tkBackend == Backend::GPU)
            {
                DeviceVector<Result> d_input;
                d_input.copyFromHost(materialized, defaultStream);

                uint32_t k = static_cast<uint32_t>(materialized.size());

                DeviceVector<Result> d_top = GPU::TopK(d_input, k, defaultStream);

                d_top.copyToHost(results, defaultStream);
                cudaStreamSynchronize(defaultStream);

                auto s = defaultStream;
                d_input.free(s);
                d_top.free(s);
            }
            else
            {
                size_t k = materialized.size();
                results = CPU::TopK<Result>(materialized, k);
            }

            dynSched.commit(s_tail, results.size() * sizeof(Result));

            printParam(pi, param);
            printResults(results);
        }

        double comp_time_end = timestamp();
        return (comp_time_end - comp_time_start) - mem_time;
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params)
    {
        Runtime runtime;
        initRuntime(cfg, graph, runtime);
        double elapsed = hybrid_exec(cfg, scheduler, graph, params, runtime);
        releaseRuntime(runtime);
        return elapsed;
    }

} // namespace BI1
