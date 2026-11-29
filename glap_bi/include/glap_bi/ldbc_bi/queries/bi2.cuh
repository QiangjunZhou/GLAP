#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <unordered_set>
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI2
{
    using BI::Date;
    using BI::LongString;
    using BI::VID;

    using BI::addDays;
    using BI::formatDate;
    using BI::stoDate;

    // Param - date:DATE|tagClass:STRING
    struct Param
    {
        Date date;
        LongString tagClass;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-2" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            Date date = stoDate(fields[0]);
            LongString tagClass = fields[1];
            params.emplace_back(Param{date, tagClass});
            return true;
        };
        if (!BI::readCSVFile(filename, processLine, 2))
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
        printf("%d-Parameter: %s %s\n", pi, formatDate(param.date).c_str(), param.tagClass.c_str());
    }

} // namespace BI2

/* Main function */
namespace BI2
{
    static const int LIMIT = 100;

    struct Result
    {
        LongString tagName;
        uint32_t countWindow1;
        uint32_t countWindow2;
        uint32_t diff;

        /* operator< for sorting by
         * diff ↓
         * tag.name ↑
         */
        bool operator<(const Result &other) const
        {
            if (diff != other.diff)
                return diff > other.diff;
            else
                return tagName < other.tagName;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%s,%u,%u,%u\n", BI::csvEscape(result.tagName).c_str(), result.countWindow1, result.countWindow2, result.diff);
        }
        printf("\n");
    }

    /* BI2: Tag evolution
     * description:
     * Find the Tags under a given $tagClass that were used in Messages
     * during in the 100-day time window starting at $date and
     * compare it with the 100-day time window that follows.
     * For the Tags and for both time windows, compute the count of Messages.
     *
     */

} // namespace BI2

namespace BI2
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    struct MessageTagInfo
    {
        BI::VID msgVid;
        BI::VID tagVid;
        uint8_t isWindow1;
    };

    // Structure to store tag count information
    struct TagCount
    {
        VID tagVid;            // Tag VID
        uint32_t countWindow1; // Count in window 1
        uint32_t countWindow2; // Count in window 2

        // Default constructor (needed for unordered_map)
        __host__ __device__ TagCount() : tagVid(0), countWindow1(0), countWindow2(0) {}

        // Constructor
        __host__ __device__ TagCount(VID vid) : tagVid(vid), countWindow1(0), countWindow2(0) {}

        // Calculate absolute difference between window counts
        __host__ __device__ uint32_t getDiff() const
        {
            return countWindow1 > countWindow2 ? countWindow1 - countWindow2 : countWindow2 - countWindow1;
        }
    };

    struct GpuTagSelector
    {
        __device__ VID operator()(const MessageTagInfo &info) const
        {
            return info.tagVid;
        }
    };

    struct GpuTagAggregator
    {
        __device__ TagCount operator()(const VID &tg, const MessageTagInfo *buf, uint32_t cnt) const
        {
            TagCount tc(tg);
            for (uint32_t i = 0; i < cnt; ++i)
            {
                tc.countWindow1 += buf[i].isWindow1;
                tc.countWindow2 += static_cast<uint8_t>(!buf[i].isWindow1);
            }
            return tc;
        }
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<uint32_t> postEdges;
        DeviceEdgeCSR<uint32_t> commentEdges;
        DeviceArray<Date> postDates;
        DeviceArray<Date> commentDates;
        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            uint32_t postEdgeCount = static_cast<uint32_t>(graph.taggedPost.value.size());
            uint32_t cmtEdgeCount = static_cast<uint32_t>(graph.taggedCmt.value.size());

            stagedBytes = (graph.taggedPost.offset.size() + graph.taggedCmt.offset.size()) * sizeof(uint32_t) +
                          (postEdgeCount + cmtEdgeCount) * sizeof(uint32_t) +
                          (graph.post.creationDate.size() + graph.comment.creationDate.size()) * sizeof(Date);

            staging.begin(stageStream, stagedBytes);

            postEdges.copyFromHost(graph.taggedPost.offset, graph.taggedPost.value, stageStream);
            commentEdges.copyFromHost(graph.taggedCmt.offset, graph.taggedCmt.value, stageStream);

            postDates.copyFromHost(graph.post.creationDate, stageStream);
            commentDates.copyFromHost(graph.comment.creationDate, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            postEdges.free(stream);
            commentEdges.free(stream);
            postDates.free(stream);
            commentDates.free(stream);
            staging.release(stream);
            stagedBytes = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<MessageTagInfo> messageTags;
        DeviceVector<TagCount> tagCounts;
        DeviceArray<uint32_t> counter;
        GPU::PinnedHostBuffer<uint32_t> hostCounter;

        void ensureCapacity(uint32_t cap, cudaStream_t stream)
        {
            if (cap == 0)
                cap = 1;
            messageTags.resize(cap, stream);
            if (counter.data == nullptr)
            {
                counter.allocate(1, stream);
            }
            if (hostCounter.data == nullptr)
            {
                hostCounter.allocate(1);
            }
        }

        void resetCounter(cudaStream_t stream)
        {
            cudaMemsetAsync(counter.data, 0, sizeof(uint32_t), stream);
        }

        void release(cudaStream_t stream = 0)
        {
            messageTags.free(stream);
            tagCounts.free(stream);
            counter.free(stream);
            hostCounter.free();
        }
    };

    struct Runtime
    {
        std::unique_ptr<GPU::StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        BI::VIDVec tagVids;
        std::vector<MessageTagInfo> hostMessageTags;
        std::vector<TagCount> tagCounts;
        std::vector<TagCount> allTagCounts;
        std::vector<Result> results;
        std::unordered_map<BI::VID, TagCount> tagCountMap;
    };

    inline void initRuntime(const Config &cfg, BI::Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto &taggedPost = graph.taggedPost;
        auto &taggedCmt = graph.taggedCmt;
        auto &post = graph.post;
        auto &comment = graph.comment;
        auto &asyncMemPool = GPU::AsyncMemPool::Instance();
        auto &hostMemPool = GPU::HostMemPool::Instance();

        const size_t graphInputBytes = (taggedPost.offset.size() + taggedCmt.offset.size()) * sizeof(uint32_t) +
                                       (taggedPost.value.size() + taggedCmt.value.size()) * sizeof(uint32_t) +
                                       (post.creationDate.size() + comment.creationDate.size()) * sizeof(Date);

        if (cfg.pool_optimization)
        {
            const size_t traversalUpper = (taggedPost.value.size() + taggedCmt.value.size()) * sizeof(MessageTagInfo);
            asyncMemPool.autoTunePoolThreshold(graphInputBytes + traversalUpper, graphInputBytes);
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

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &tagClassMap = graph.tagClassMap;
        auto &tagClassTag = graph.tagClassTag;
        auto &tagClassTagNaive = graph.tagClassTagNaive;

        auto &tag = graph.tag;
        auto &post = graph.post;
        auto &comment = graph.comment;
        auto &taggedPost = graph.taggedPost;
        auto &taggedCmt = graph.taggedCmt;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        bool range_view = cfg.range_view;
        size_t graphInputBytes = (taggedPost.offset.size() + taggedCmt.offset.size()) * sizeof(uint32_t) +
                                 (taggedPost.value.size() + taggedCmt.value.size()) * sizeof(uint32_t) +
                                 (post.creationDate.size() + comment.creationDate.size()) * sizeof(Date);

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostMessageTags = runtime.hostMessageTags;
        auto &tagCounts = runtime.tagCounts;
        auto &allTagCounts = runtime.allTagCounts;
        auto &results = runtime.results;

        for (uint32_t pi = 0; pi < cfg.num_params; pi++)
        {
            auto param = params[pi];
            auto date = param.date;
            auto tagClass_vid = tagClassMap[param.tagClass];

            // Compute window boundaries
            Date window1 = addDays(date, 100);
            Date window2 = addDays(date, 200);

            // Get tags under the tagClass
            auto tagRange = GetRangeFromIndex(tagClassTag, tagClass_vid);
            BI::VID start_tag = tagRange.first;
            BI::VID end_tag = tagRange.second;

            auto tag_num = end_tag - start_tag;
            auto postStart = taggedPost.offset[start_tag];
            auto postEnd = taggedPost.offset[end_tag];
            auto post_num = postEnd - postStart;
            auto cmtStart = taggedCmt.offset[start_tag];
            auto cmtEnd = taggedCmt.offset[end_tag];
            auto cmt_num = cmtEnd - cmtStart;

            auto &tagVids = runtime.tagVids;
            tagVids.clear();
            tagClassTagNaive.getValue(tagClass_vid, tagVids);

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            auto p0_data = static_cast<size_t>(post_num + cmt_num) * sizeof(MessageTagInfo);
            auto p1_data = static_cast<size_t>(std::max<VID>(1, tag_num)) * sizeof(TagCount);
            infos[0] = ScheduleInfo(p0_data, OperationType::Traversal, DataComplexity::Simple);
            attachStagingProbe(infos[0], gpuStage.staging, p1_data,
                               static_cast<double>(cfg.copy_speed), defaultStream);
            infos[1] = infos[0];

            const size_t traversal_edges = static_cast<size_t>(post_num > cmt_num ? post_num : cmt_num);
            infos[0].src = static_cast<size_t>(tag_num);
            infos[0].edges = traversal_edges;
            infos[0].atomic_process = true;
            PipelineSpec p1{{1, 2}, p1_data, DataComplexity::Simple};
            infos[3].dataComplexity = DataComplexity::Complex;

            DynamicScheduler sched(scheduler, plan, infos, {p1});

            hostMessageTags.clear();
            tagCounts.clear();
            allTagCounts.clear();
            results.clear();
            const size_t msgTagCap = static_cast<size_t>(post_num + cmt_num);
            if (hostMessageTags.capacity() < msgTagCap)
            {
                hostMessageTags.reserve(msgTagCap);
            }
            if (tagCounts.capacity() < static_cast<size_t>(tag_num))
            {
                tagCounts.reserve(static_cast<size_t>(tag_num));
            }
            if (allTagCounts.capacity() < static_cast<size_t>(tag_num))
            {
                allTagCounts.reserve(static_cast<size_t>(tag_num));
            }
            if (results.capacity() < static_cast<size_t>(tag_num))
            {
                results.reserve(static_cast<size_t>(tag_num));
            }

            // Step 0: Traversal
            auto s_trav = sched.decideNext();
            Backend travBackend = s_trav.backend;
            size_t producedMsgTagBytes = 0;
            uint32_t totalMsgTags = 0;
            bool msgTagsOnDevice = false;
            bool msgTagsOnHost = false;

            if (travBackend == Backend::GPU && (post_num + cmt_num) > 0)
            {
                if (s_trav.waitBeforeExecute && s_trav.waitFn)
                    s_trav.waitFn();

                // Use stream pool so post/comment traversals can overlap
                auto controlHandle = defaultHandle;
                auto postHandle = streams.next();
                auto commentHandle = streams.next();

                // Ensure staged CSR/date buffers are visible before traversal starts
                streams.wait_on(postHandle, gpuStage.staging.readyEvent);
                streams.wait_on(commentHandle, gpuStage.staging.readyEvent);

                gpuBuf.ensureCapacity(static_cast<uint32_t>(post_num + cmt_num), controlHandle.stream);
                gpuBuf.resetCounter(controlHandle.stream);

                // Make sure traversal streams observe the reset counter
                auto resetEvent = streams.record_event(controlHandle);
                if (postHandle.idx != controlHandle.idx)
                    streams.wait_on(postHandle, resetEvent);
                if (commentHandle.idx != controlHandle.idx)
                    streams.wait_on(commentHandle, resetEvent);

                auto postFilter = [dates = gpuStage.postDates, date, window2] __device__(uint32_t msgVid)
                {
                    Date dt = dates[msgVid];
                    return dt >= date && dt < window2;
                };
                auto postProcess = [out = gpuBuf.messageTags.data,
                                    counter = gpuBuf.counter.data,
                                    dates = gpuStage.postDates,
                                    offset = start_tag,
                                    window1] __device__(uint32_t local_tag, uint32_t msgVid)
                {
                    uint32_t idx = atomicAdd(counter, 1u);
                    out[idx] = MessageTagInfo{msgVid, local_tag + offset, static_cast<uint8_t>(dates[msgVid] < window1)};
                };
                GPU::TraversalEdges(
                    gpuStage.postEdges,
                    start_tag, tag_num,
                    0, gpuStage.postEdges.dst.size(),
                    GPU::NullFilter{}, postFilter, postProcess, postHandle.stream);

                auto cmtFilter = [dates = gpuStage.commentDates, date, window2] __device__(uint32_t msgVid)
                {
                    Date dt = dates[msgVid];
                    return dt >= date && dt < window2;
                };
                auto cmtProcess = [out = gpuBuf.messageTags.data,
                                   counter = gpuBuf.counter.data,
                                   dates = gpuStage.commentDates,
                                   offset = start_tag,
                                   window1] __device__(uint32_t local_tag, uint32_t msgVid)
                {
                    uint32_t idx = atomicAdd(counter, 1u);
                    out[idx] = MessageTagInfo{msgVid, local_tag + offset, static_cast<uint8_t>(dates[msgVid] < window1)};
                };

                GPU::TraversalEdges(
                    gpuStage.commentEdges,
                    start_tag, tag_num,
                    0, gpuStage.commentEdges.dst.size(),
                    GPU::NullFilter{}, cmtFilter, cmtProcess, commentHandle.stream);

                // Wait for both traversals to finish before sizing/copying
                auto postEvent = streams.record_event(postHandle);
                auto cmtEvent = streams.record_event(commentHandle);
                if (controlHandle.idx != postHandle.idx)
                    streams.wait_on(controlHandle, postEvent);
                if (controlHandle.idx != commentHandle.idx)
                    streams.wait_on(controlHandle, cmtEvent);

                gpuBuf.counter.copyToHost(gpuBuf.hostCounter.data, 1, controlHandle.stream);
                gpuBuf.messageTags.setsize(gpuBuf.counter.data, controlHandle.stream);
                cudaStreamSynchronize(controlHandle.stream);

                totalMsgTags = gpuBuf.hostCounter.data[0];
                producedMsgTagBytes = static_cast<size_t>(totalMsgTags) * sizeof(MessageTagInfo);
                msgTagsOnDevice = totalMsgTags > 0;
            }
            else
            {
                auto dateFilter_post = [&date, &window2, &post](BI::VID srcVid)
                {
                    auto msgDate = post.creationDate[srcVid];
                    return msgDate >= date && msgDate < window2;
                };
                auto dateFilter_cmt = [&date, &window2, &comment](BI::VID srcVid)
                {
                    auto msgDate = comment.creationDate[srcVid];
                    return msgDate >= date && msgDate < window2;
                };
                auto trueFilter = [](BI::VID)
                { return true; };
                auto processTagMessage_post = [&window1, &post](BI::VID tagVid, BI::VID msgVid)
                {
                    auto msgDate = post.creationDate[msgVid];
                    return MessageTagInfo{msgVid, tagVid, static_cast<uint8_t>(msgDate < window1)};
                };
                auto processTagMessage_cmt = [&window1, &comment](BI::VID tagVid, BI::VID msgVid)
                {
                    auto msgDate = comment.creationDate[msgVid];
                    return MessageTagInfo{msgVid, tagVid, static_cast<uint8_t>(msgDate < window1)};
                };

                if (range_view)
                {
                    auto postTagInfos = GLAP::CPU::TraversalEdges(
                        taggedPost, start_tag, end_tag,
                        trueFilter, dateFilter_post, processTagMessage_post, post_num);

                    auto commentTagInfos = GLAP::CPU::TraversalEdges(
                        taggedCmt, start_tag, end_tag,
                        trueFilter, dateFilter_cmt, processTagMessage_cmt, cmt_num);

                    hostMessageTags.reserve(postTagInfos.size() + commentTagInfos.size());
                    hostMessageTags.insert(hostMessageTags.end(), postTagInfos.begin(), postTagInfos.end());
                    hostMessageTags.insert(hostMessageTags.end(), commentTagInfos.begin(), commentTagInfos.end());
                }
                else
                {
                    for (auto tagVid : tagVids)
                    {
                        auto postTagInfos = GLAP::CPU::TraversalEdges(
                            taggedPost, tagVid, tagVid + 1,
                            trueFilter, dateFilter_post, processTagMessage_post, post_num);

                        auto commentTagInfos = GLAP::CPU::TraversalEdges(
                            taggedCmt, tagVid, tagVid + 1,
                            trueFilter, dateFilter_cmt, processTagMessage_cmt, cmt_num);

                        hostMessageTags.insert(hostMessageTags.end(), postTagInfos.begin(), postTagInfos.end());
                        hostMessageTags.insert(hostMessageTags.end(), commentTagInfos.begin(), commentTagInfos.end());
                    }
                }
                totalMsgTags = static_cast<uint32_t>(hostMessageTags.size());
                producedMsgTagBytes = hostMessageTags.size() * sizeof(MessageTagInfo);
                msgTagsOnHost = !hostMessageTags.empty();
            }

            sched.commit(s_trav, producedMsgTagBytes);

            // Step 1: GroupBy + Aggregate
            auto s_groupAgg = sched.decideNext();
            Backend gaBackend = s_groupAgg.backend;

            if (totalMsgTags == 0)
            {
                tagCounts.clear();
            }
            else if (gaBackend == Backend::GPU)
            {
                auto stream = defaultStream;
                if (!msgTagsOnDevice)
                {
                    gpuBuf.messageTags.copyFromHost(hostMessageTags, stream);
                }

                auto groups = GPU::GroupBy<VID, MessageTagInfo>(
                    gpuBuf.messageTags, GpuTagSelector{}, stream);

                gpuBuf.tagCounts.free(stream);
                gpuBuf.tagCounts = GPU::Aggregate<VID, MessageTagInfo, TagCount>(
                    groups, GpuTagAggregator{}, stream);

                gpuBuf.tagCounts.copyToHost(tagCounts, stream);
                cudaStreamSynchronize(stream);
                groups.free(stream);
            }
            else
            {
                if (!msgTagsOnHost)
                {
                    gpuBuf.messageTags.copyToHost(hostMessageTags, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                }

                auto tagSelector = [](const MessageTagInfo &mti) -> BI::VID
                { return mti.tagVid; };
                auto tagGroups = GLAP::CPU::GroupBy<BI::VID, MessageTagInfo, BI::VIDHash>(
                    hostMessageTags, tagSelector);

                auto aggregator = [](const BI::VID &tagVid, const std::vector<MessageTagInfo> &msgs) -> TagCount
                {
                    TagCount tc(tagVid);
                    for (const auto &msg : msgs)
                    {
                        tc.countWindow1 += msg.isWindow1;
                        tc.countWindow2 += static_cast<uint8_t>(!msg.isWindow1);
                    }
                    return tc;
                };
                tagCounts = GLAP::CPU::Aggregate<decltype(tagGroups), TagCount>(tagGroups, aggregator);
            }

            sched.commit(s_groupAgg, tagCounts.size() * sizeof(TagCount));

            auto &tagCountMap = runtime.tagCountMap;
            tagCountMap.clear();
            tagCountMap.reserve(tagCounts.size() * 2 + 1);
            for (const auto &tc : tagCounts)
            {
                tagCountMap[tc.tagVid] = tc;
            }

            for (auto tagVid = start_tag; tagVid < end_tag; tagVid++)
            {
                auto it = tagCountMap.find(tagVid);
                if (it != tagCountMap.end())
                    allTagCounts.push_back(it->second);
                else
                    allTagCounts.emplace_back(tagVid);
            }

            // Step 2: TopK
            auto s_topk = sched.decideNext();

            for (const auto &tc : allTagCounts)
            {
                auto tagName = tag.name.getStr(tc.tagVid);
                results.push_back(Result{tagName, tc.countWindow1, tc.countWindow2, tc.getDiff()});
            }

            results = GLAP::CPU::TopK(results, LIMIT);

            sched.commit(s_topk, results.size() * sizeof(Result));

            printParam(pi, param);
            printResults(results);
        }

        double comp_time_end = timestamp();
        return (comp_time_end - comp_time_start) - mem_time;
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        Runtime runtime;
        initRuntime(cfg, graph, runtime);
        double elapsed = hybrid_exec(cfg, scheduler, graph, params, runtime);
        releaseRuntime(runtime);
        return elapsed;
    }

} // namespace BI2
