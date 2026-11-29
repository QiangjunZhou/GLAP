#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI3
{
    using namespace BI;

    // Param - tagClass:STRING|country:STRING
    struct Param
    {
        LongString tagClass;
        LongString country;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-3" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString tagClass = fields[0];
            LongString country = fields[1];
            params.emplace_back(Param{tagClass, country});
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
        printf("%d-Parameter: %s %s\n", pi, param.tagClass.c_str(), param.country.c_str());
    }
}

/* Main function */
namespace BI3
{
    using namespace BI;

    static const int LIMIT = 20;

    struct Result
    {
        ID ForumId;
        LongString title;
        DateTime creationDate;
        ID PersonId;
        uint32_t messageCount;

        /* operator< for sorting by
         * messageCount ↓
         * forum.id ↑
         */
        bool operator<(const Result &other) const
        {
            if (messageCount != other.messageCount)
                return messageCount > other.messageCount;
            else
                return ForumId < other.ForumId;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%ld,%s,%s,%ld,%u\n", result.ForumId, BI::csvEscape(result.title).c_str(),
                   formatDateTime(result.creationDate).c_str(), result.PersonId, result.messageCount);
        }
        printf("\n");
    }

    /* BI3: Popular topics in a country
     * description:
     * Given a $tagClass and a $country, find all the Forums created in the given $country,
     * containing at least one Message with Tags belonging directly to the given $tagClass,
     * and count the Messages by the Forum which contains them.
     *
     * The location of a Forum is identified by the location of the Forum’s moderator.
     */

}

namespace BI3
{
    using namespace GLAP;
    using namespace GLAP::Hybrid;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace BI;

    // Intermediate struct to store a forum and its moderator
    struct ForumModeratorInfo
    {
        VID forum_vid;
        VID person_vid;
    };

    struct ForumCount
    {
        ID forumId;
        VID forumVid;
        uint32_t messageCount;

        __host__ __device__ ForumCount() : forumId(0), forumVid(0), messageCount(0) {}
        __host__ __device__ ForumCount(VID f, uint32_t cnt = 0, ID fid = 0) : forumId(fid), forumVid(f), messageCount(cnt) {}

        __host__ __device__ bool operator<(const ForumCount &other) const
        {
            if (messageCount != other.messageCount)
                return messageCount > other.messageCount;
            return forumId < other.forumId;
        }
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<uint32_t> taggedPost;
        DeviceEdgeCSR<uint32_t> taggedCmt;
        DeviceArray<VID> postForum;
        DeviceArray<VID> cmtForum;
        DeviceArray<ID> forumIds;
        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            uint32_t postEdgeCount = static_cast<uint32_t>(graph.taggedPost.value.size());
            uint32_t cmtEdgeCount = static_cast<uint32_t>(graph.taggedCmt.value.size());

            stagedBytes = (graph.taggedPost.offset.size() + graph.taggedCmt.offset.size()) * sizeof(uint32_t) +
                          (postEdgeCount + cmtEdgeCount) * sizeof(uint32_t) +
                          (graph.postForum.size() + graph.cmtForum.size()) * sizeof(VID) +
                          (graph.forum.id.size()) * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            taggedPost.copyFromHost(graph.taggedPost.offset, graph.taggedPost.value, stageStream);
            taggedCmt.copyFromHost(graph.taggedCmt.offset, graph.taggedCmt.value, stageStream);
            postForum.copyFromHost(graph.postForum, stageStream);
            cmtForum.copyFromHost(graph.cmtForum, stageStream);
            forumIds.copyFromHost(graph.forum.id, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            taggedPost.free(stream);
            taggedCmt.free(stream);
            postForum.free(stream);
            cmtForum.free(stream);
            forumIds.free(stream);
            staging.release(stream);
            stagedBytes = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<VID> forumMessages;
        DeviceVector<ForumCount> forumCounts;
        DeviceArray<uint32_t> counter;
        DeviceArray<uint32_t> postSeen;
        DeviceArray<uint32_t> commentSeen;
        DeviceArray<uint8_t> forumMask;
        GPU::PinnedHostBuffer<uint32_t> hostCounter;

        void ensureCapacity(uint32_t postCap, uint32_t cmtCap, uint32_t forumCap, cudaStream_t stream)
        {
            forumMessages.resize(postCap + cmtCap, stream);
            if (postSeen.data == nullptr)
                postSeen.allocate(postCap, stream);
            if (commentSeen.data == nullptr)
                commentSeen.allocate(cmtCap, stream);
            if (forumMask.data == nullptr)
                forumMask.allocate(forumCap, stream);
            if (counter.data == nullptr)
                counter.allocate(1, stream);
            if (hostCounter.data == nullptr)
                hostCounter.allocate(1);
        }

        void reset(uint32_t postCap, uint32_t cmtCap, uint32_t forumCap, cudaStream_t stream)
        {
            cudaMemsetAsync(postSeen.data, 0, static_cast<size_t>(postCap) * sizeof(uint32_t), stream);
            cudaMemsetAsync(commentSeen.data, 0, static_cast<size_t>(cmtCap) * sizeof(uint32_t), stream);
            cudaMemsetAsync(forumMask.data, 0, static_cast<size_t>(forumCap) * sizeof(uint8_t), stream);
            cudaMemsetAsync(counter.data, 0, sizeof(uint32_t), stream);
        }

        void release(cudaStream_t stream = 0)
        {
            forumMessages.free(stream);
            forumCounts.free(stream);
            counter.free(stream);
            postSeen.free(stream);
            commentSeen.free(stream);
            forumMask.free(stream);
            hostCounter.free();
        }
    };

    struct HostReusableBuffers
    {
        std::vector<uint8_t> postSeen;
        std::vector<uint8_t> commentSeen;
        GPU::PinnedHostBuffer<uint8_t> forumMask;
        std::vector<VID> forumMessages;
        std::vector<ForumCount> forumCounts;

        void ensureCapacity(size_t postCap, size_t cmtCap, size_t forumCap)
        {
            postSeen.assign(postCap, 0);
            commentSeen.assign(cmtCap, 0);
            forumMask.allocate(forumCap);
            std::fill(forumMask.begin(), forumMask.end(), 0);
        }

        void resetMasks()
        {
            std::fill(postSeen.begin(), postSeen.end(), 0);
            std::fill(commentSeen.begin(), commentSeen.end(), 0);
            std::fill(forumMask.begin(), forumMask.end(), 0);
        }

        void release()
        {
            forumMask.free();
        }
    };

    struct Runtime
    {
        std::unique_ptr<GPU::StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        HostReusableBuffers hostBuf;
    };

    inline void initRuntime(const Config &cfg, BI::Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto &taggedPost = graph.taggedPost;
        auto &taggedCmt = graph.taggedCmt;
        auto &postForum = graph.postForum;
        auto &cmtForum = graph.cmtForum;
        auto &asyncMemPool = GPU::AsyncMemPool::Instance();
        auto &hostMemPool = GPU::HostMemPool::Instance();

        const size_t graphInputBytes = (taggedPost.offset.size() + taggedCmt.offset.size()) * sizeof(uint32_t) +
                                       (taggedPost.value.size() + taggedCmt.value.size()) * sizeof(uint32_t) +
                                       (postForum.size() + cmtForum.size()) * sizeof(VID);

        if (cfg.pool_optimization)
        {
            const size_t traversalUpper = (taggedPost.value.size() + taggedCmt.value.size()) * sizeof(VID);
            asyncMemPool.autoTunePoolThreshold(graphInputBytes + traversalUpper, graphInputBytes);
            hostMemPool.useCustomPool(0);
        }

        runtime.streams = std::make_unique<GPU::StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;
        runtime.gpuStage.launch(graph, stageStream);
        runtime.gpuBuf.ensureCapacity(static_cast<uint32_t>(graph.postNum), static_cast<uint32_t>(graph.commentNum), static_cast<uint32_t>(graph.forumNum), defaultStream);
        runtime.hostBuf.ensureCapacity(graph.postNum, graph.commentNum, graph.forumNum);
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
        runtime.hostBuf.release();
        runtime.streams.reset();
    }

    template <typename TaggedEdgeCSR>
    static inline std::vector<VID> collectTaggedMessages(
        const TaggedEdgeCSR &taggedEdge, const Graph &graph,
        VID tagClass_vid, uint32_t msgNum, bool range_view)
    {
        auto trueFilter = [](auto)
        { return true; };

        std::vector<VID> out;

        if (range_view)
        {
            auto tagRange = CPU::GetRangeFromIndex(graph.tagClassTag, tagClass_vid);
            VID start_tag = tagRange.first;
            VID end_tag = tagRange.second;

            // Return message VID directly
            out = CPU::TraversalEdges(
                taggedEdge,
                start_tag, end_tag,
                trueFilter, trueFilter,
                [](VID, VID msg)
                { return msg; },
                msgNum);
        }
        else
        {
            VIDVec tagVids;
            graph.tagClassTagNaive.getValue(tagClass_vid, tagVids);

            // Flat-map manually
            for (auto tagVid : tagVids)
            {
                auto part = CPU::TraversalEdges(
                    taggedEdge,
                    tagVid, tagVid + 1,
                    trueFilter, trueFilter,
                    [](VID, VID msg)
                    { return msg; },
                    msgNum);

                out.insert(out.end(), part.begin(), part.end());
            }
        }
        return out;
    }

    static inline std::vector<ForumModeratorInfo> collectCandidateForums(
        const Graph &graph, const Param &param, bool range_view)
    {
        auto cn_vid = graph.placeMap.at(param.country);

        auto process = [](VID person_vid, VID forum_vid)
        {
            return ForumModeratorInfo{forum_vid, person_vid};
        };

        std::vector<ForumModeratorInfo> candidateForums;

        if (range_view)
        {
            auto cityRange = CPU::GetRangeFromIndex(graph.cntyCity, cn_vid);
            auto personRange = CPU::GetCustomRangeFromIndex(graph.cityPerson, cityRange.first, cityRange.second);

            candidateForums = CPU::TraversalExpand(
                graph.perModForum,
                personRange.first, personRange.second,
                process);
        }
        else
        {
            std::vector<VID> cityVids;
            graph.cntyCityNaive.getValue(cn_vid, cityVids);

            for (auto cityVid : cityVids)
            {
                std::vector<VID> personVids;
                graph.cityPersonNaive.getValue(cityVid, personVids);

                for (auto personVid : personVids)
                {
                    auto part = CPU::TraversalExpand(
                        graph.perModForum,
                        personVid, personVid + 1,
                        process);

                    candidateForums.insert(candidateForums.end(), part.begin(), part.end());
                }
            }
        }
        return candidateForums;
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &tagClassMap = graph.tagClassMap;
        auto &tagClassTag = graph.tagClassTag;
        auto &tagClassTagNaive = graph.tagClassTagNaive;

        auto &taggedPost = graph.taggedPost;
        auto &taggedCmt = graph.taggedCmt;
        auto &postForum = graph.postForum;
        auto &cmtForum = graph.cmtForum;
        auto forumNum = graph.forumNum;
        auto &postNum = graph.postNum;
        auto &cmtNum = graph.commentNum;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        size_t graphInputBytes = (taggedPost.offset.size() + taggedCmt.offset.size()) * sizeof(uint32_t) +
                                 (taggedPost.value.size() + taggedCmt.value.size()) * sizeof(uint32_t) +
                                 (postForum.size() + cmtForum.size()) * sizeof(VID);

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;

        const bool range_view = cfg.range_view;

        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const auto tagClass_vid = tagClassMap.at(param.tagClass);

            auto candidateForums = collectCandidateForums(graph, param, range_view);
            if (candidateForums.empty())
            {
                printParam(pi, param);
                std::vector<Result> empty;
                printResults(empty);
                continue;
            }

            std::unordered_map<VID, VID> forumModerator;
            forumModerator.reserve(candidateForums.size() * 2 + 1);
            for (const auto &fm : candidateForums)
            {
                forumModerator[fm.forum_vid] = fm.person_vid;
            }

            hostBuf.resetMasks();
            for (const auto &fm : candidateForums)
            {
                hostBuf.forumMask[fm.forum_vid] = 1;
            }

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::TopK,
                OperationType::Projection};

            std::vector<ScheduleInfo> infos(plan.size());
            size_t travUpper = (taggedPost.value.size() + taggedCmt.value.size()) * sizeof(VID);

            // Define ScheduleInfo and PipelineSpec
            // [0]
            infos[0] = ScheduleInfo(travUpper + graphInputBytes, OperationType::Traversal, DataComplexity::Simple);
            size_t traversal_src = 0;
            size_t post_edges = 0;
            size_t cmt_edges = 0;
            if (range_view)
            {
                auto tagRange = CPU::GetRangeFromIndex(tagClassTag, tagClass_vid);
                VID start_tag = tagRange.first;
                VID end_tag = tagRange.second;
                traversal_src = static_cast<size_t>(end_tag - start_tag);
                if (traversal_src > 0)
                {
                    post_edges = static_cast<size_t>(taggedPost.offset[end_tag] - taggedPost.offset[start_tag]);
                    cmt_edges = static_cast<size_t>(taggedCmt.offset[end_tag] - taggedCmt.offset[start_tag]);
                }
            }
            else
            {
                VIDVec tagVids;
                tagClassTagNaive.getValue(tagClass_vid, tagVids);
                traversal_src = static_cast<size_t>(tagVids.size());
                for (auto tagVid : tagVids)
                {
                    post_edges += static_cast<size_t>(taggedPost.offset[tagVid + 1] - taggedPost.offset[tagVid]);
                    cmt_edges += static_cast<size_t>(taggedCmt.offset[tagVid + 1] - taggedCmt.offset[tagVid]);
                }
            }
            const size_t traversal_edges = post_edges > cmt_edges ? post_edges : cmt_edges;
            infos[0].src = traversal_src;
            infos[0].edges = traversal_edges;
            infos[0].atomic_process = true;
            attachStagingProbe(infos[0], gpuStage.staging, (postNum + cmtNum) * sizeof(VID), static_cast<double>(cfg.copy_speed), defaultStream);
            // [1, 2] pipeline
            infos[1] = ScheduleInfo((postNum + cmtNum) * sizeof(VID) + graphInputBytes, OperationType::GroupBy, DataComplexity::Simple);
            attachStagingProbe(infos[1], gpuStage.staging, forumNum * sizeof(ForumCount), static_cast<double>(cfg.copy_speed), defaultStream);
            infos[2] = ScheduleInfo(forumNum * sizeof(ForumCount) + graphInputBytes, OperationType::Aggregate, DataComplexity::Simple);
            PipelineSpec computePipe{{1, 2}, (postNum + cmtNum) * sizeof(VID) + graphInputBytes, DataComplexity::Simple};
            // [3]
            infos[3] = ScheduleInfo(forumNum * sizeof(ForumCount) + graphInputBytes, OperationType::TopK, DataComplexity::Simple);
            attachStagingProbe(infos[3], gpuStage.staging, forumNum * sizeof(ForumCount), static_cast<double>(cfg.copy_speed), defaultStream);
            // [4]
            infos[4] = ScheduleInfo(forumNum * sizeof(Result) + graphInputBytes, OperationType::Projection, DataComplexity::Complex);

            DynamicScheduler dynSched(scheduler, plan, infos, {computePipe});

            hostBuf.forumMessages.clear();
            hostBuf.forumCounts.clear();
            std::vector<ForumCount> topCounts;
            std::vector<Result> results;
            bool countsOnDevice = false;

            // Step 1: Traversal (Tag -> Message -> Forum)
            auto s_trav = dynSched.decideNext();
            Backend travBackend = s_trav.backend;

            uint32_t totalMsgs = 0;
            size_t producedBytes = 0;
            bool msgsOnDevice = false;
            bool msgsOnHost = false;

            if (travBackend == Backend::GPU)
            {
                if (s_trav.waitBeforeExecute && s_trav.waitFn)
                    s_trav.waitFn();

                auto postHandle = streams.next();
                auto cmtHandle = streams.next();
                auto postStream = postHandle.stream;
                auto cmtStream = cmtHandle.stream;

                // ensure kernel streams wait for data allocation/copy
                streams.wait_on(postHandle, gpuStage.staging.readyEvent);
                streams.wait_on(cmtHandle, gpuStage.staging.readyEvent);

                gpuBuf.ensureCapacity(static_cast<uint32_t>(postNum), static_cast<uint32_t>(cmtNum), static_cast<uint32_t>(forumNum), postStream);
                gpuBuf.reset(static_cast<uint32_t>(postNum), static_cast<uint32_t>(cmtNum), static_cast<uint32_t>(forumNum), postStream);

                gpuBuf.forumMask.copyFromHost(hostBuf.forumMask.data, static_cast<uint32_t>(forumNum), postStream);

                auto resetReady = streams.record_event(postHandle);
                streams.wait_on(cmtHandle, resetReady);

                auto processPost = [out = gpuBuf.forumMessages.data,
                                    counter = gpuBuf.counter.data,
                                    postForum = gpuStage.postForum.data,
                                    seen = gpuBuf.postSeen.data,
                                    forumMask = gpuBuf.forumMask.data] __device__(uint32_t, uint32_t postVid)
                {
                    auto forum = postForum[postVid];
                    if (!forumMask[forum])
                        return;
                    if (atomicCAS(seen + postVid, 0u, 1u) == 0u)
                    {
                        uint32_t idx = atomicAdd(counter, 1u);
                        out[idx] = forum;
                    }
                };

                auto processCmt = [out = gpuBuf.forumMessages.data,
                                   counter = gpuBuf.counter.data,
                                   cmtForum = gpuStage.cmtForum.data,
                                   seen = gpuBuf.commentSeen.data,
                                   forumMask = gpuBuf.forumMask.data] __device__(uint32_t, uint32_t cmtVid)
                {
                    auto forum = cmtForum[cmtVid];
                    if (!forumMask[forum])
                        return;
                    if (atomicCAS(seen + cmtVid, 0u, 1u) == 0u)
                    {
                        uint32_t idx = atomicAdd(counter, 1u);
                        out[idx] = forum;
                    }
                };

                if (range_view)
                {
                    auto tagRange = CPU::GetRangeFromIndex(tagClassTag, tagClass_vid);
                    VID start_tag = tagRange.first;
                    VID end_tag = tagRange.second;
                    VID tag_num = end_tag - start_tag;

                    GPU::TraversalEdges(
                        gpuStage.taggedPost,
                        static_cast<uint32_t>(start_tag), static_cast<uint32_t>(tag_num),
                        0, gpuStage.taggedPost.dst.size(),
                        GPU::NullFilter{}, GPU::NullFilter{}, processPost, postStream);

                    GPU::TraversalEdges(
                        gpuStage.taggedCmt,
                        static_cast<uint32_t>(start_tag), static_cast<uint32_t>(tag_num),
                        0, gpuStage.taggedCmt.dst.size(),
                        GPU::NullFilter{}, GPU::NullFilter{}, processCmt, cmtStream);
                }
                else
                {
                    VIDVec tagVids;
                    tagClassTagNaive.getValue(tagClass_vid, tagVids);
                    for (auto tagVid : tagVids)
                    {
                        GPU::TraversalEdges(
                            gpuStage.taggedPost,
                            static_cast<uint32_t>(tagVid), 1,
                            0, gpuStage.taggedPost.dst.size(),
                            GPU::NullFilter{}, GPU::NullFilter{}, processPost, postStream);

                        GPU::TraversalEdges(
                            gpuStage.taggedCmt,
                            static_cast<uint32_t>(tagVid), 1,
                            0, gpuStage.taggedCmt.dst.size(),
                            GPU::NullFilter{}, GPU::NullFilter{}, processCmt, cmtStream);
                    }
                }

                auto postEvent = streams.record_event(postHandle);
                auto cmtEvent = streams.record_event(cmtHandle);

                streams.wait_on(postHandle, cmtEvent);

                gpuBuf.counter.copyToHost(gpuBuf.hostCounter.data, 1, postHandle.stream);
                gpuBuf.forumMessages.setsize(gpuBuf.counter.data, postHandle.stream);
                cudaStreamSynchronize(postHandle.stream);

                totalMsgs = gpuBuf.hostCounter.data[0];
                producedBytes = static_cast<size_t>(totalMsgs) * sizeof(VID);
                msgsOnDevice = totalMsgs > 0;
            }
            else
            {
                auto relevantPostIds = collectTaggedMessages(
                    taggedPost, graph, tagClass_vid, postNum, range_view);

                auto relevantCommentIds = collectTaggedMessages(
                    taggedCmt, graph, tagClass_vid, cmtNum, range_view);

                for (auto postVid : relevantPostIds)
                {
                    if (hostBuf.postSeen[postVid])
                        continue;
                    hostBuf.postSeen[postVid] = 1;
                    auto forumVid = postForum[postVid];
                    if (hostBuf.forumMask[forumVid])
                        hostBuf.forumMessages.push_back(forumVid);
                }

                for (auto cmtVid : relevantCommentIds)
                {
                    if (hostBuf.commentSeen[cmtVid])
                        continue;
                    hostBuf.commentSeen[cmtVid] = 1;
                    auto forumVid = cmtForum[cmtVid];
                    if (hostBuf.forumMask[forumVid])
                        hostBuf.forumMessages.push_back(forumVid);
                }

                totalMsgs = static_cast<uint32_t>(hostBuf.forumMessages.size());
                producedBytes = hostBuf.forumMessages.size() * sizeof(VID);
                msgsOnHost = totalMsgs > 0;
            }

            dynSched.commit(s_trav, producedBytes);

            // Step 2: GroupBy + Aggregate (per forum)
            auto s_group = dynSched.decideNext();
            Backend groupBackend = s_group.backend;

            if (totalMsgs == 0)
            {
                hostBuf.forumCounts.clear();
            }
            else if (groupBackend == Backend::GPU)
            {
                auto stream = defaultStream;
                if (!msgsOnDevice)
                {
                    gpuBuf.forumMessages.copyFromHost(hostBuf.forumMessages, stream);
                }

                auto groups = GPU::GroupBy<VID, VID>(
                    gpuBuf.forumMessages,
                    [] __device__(const VID &forumVid)
                    { return forumVid; },
                    stream);

                gpuBuf.forumCounts.free(stream);
                gpuBuf.forumCounts = GPU::Aggregate<VID, VID, ForumCount>(
                    groups,
                    [forumIds = gpuStage.forumIds.data] __device__(const VID &forumVid, const VID *, uint32_t cnt)
                    { return ForumCount(forumVid, cnt, forumIds[forumVid]); },
                    stream);

                countsOnDevice = gpuBuf.forumCounts.size() > 0;
                gpuBuf.forumCounts.copyToHost(hostBuf.forumCounts, stream);
                cudaStreamSynchronize(stream);
                groups.free(stream);
            }
            else
            {
                if (!msgsOnHost)
                {
                    gpuBuf.forumMessages.copyToHost(hostBuf.forumMessages, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                }

                auto selector = [](const VID &forumVid) -> VID
                { return forumVid; };

                auto groups = CPU::GroupBy<VID, VID, VIDHash>(
                    hostBuf.forumMessages, selector);

                auto aggregator = [](const VID &forumVid, const std::vector<VID> &msgs) -> ForumCount
                { return ForumCount(forumVid, static_cast<uint32_t>(msgs.size()), 0); };

                hostBuf.forumCounts = CPU::Aggregate<decltype(groups), ForumCount>(groups, aggregator);

                for (auto &fc : hostBuf.forumCounts)
                {
                    fc.forumId = graph.forum.id[fc.forumVid];
                }
            }

            dynSched.commit(s_group, hostBuf.forumCounts.size() * sizeof(ForumCount));

            // Step 3: TopK on ForumCount
            auto s_topk = dynSched.decideNext();
            Backend topkBackend = s_topk.backend;

            uint32_t topkK = static_cast<uint32_t>(std::min<size_t>(LIMIT, hostBuf.forumCounts.size()));

            if (hostBuf.forumCounts.empty())
            {
                topCounts.clear();
            }
            else if (topkBackend == Backend::GPU && topkK > 0)
            {
                auto stream = defaultStream;
                if (!countsOnDevice)
                {
                    gpuBuf.forumCounts.copyFromHost(hostBuf.forumCounts, stream);
                }

                auto d_top = GPU::TopK(gpuBuf.forumCounts, topkK, stream);
                d_top.copyToHost(topCounts, stream);
                cudaStreamSynchronize(stream);
                d_top.free(stream);
            }
            else
            {
                topCounts = CPU::TopK(hostBuf.forumCounts, topkK);
            }

            dynSched.commit(s_topk, topCounts.size() * sizeof(ForumCount));

            // Step 4: Projection (join moderator + strings)
            auto s_proj = dynSched.decideNext();
            (void)s_proj;

            results.clear();
            results = CPU::Projection<Result>(
                static_cast<uint32_t>(topCounts.size()),
                [&](uint32_t i) -> Result
                {
                    const auto &fc = topCounts[i];
                    auto it = forumModerator.find(fc.forumVid);
                    return {
                        fc.forumId,
                        graph.forum.title.getStr(fc.forumVid),
                        graph.forum.creationDate[fc.forumVid],
                        graph.person.id[it->second],
                        fc.messageCount};
                });

            dynSched.commit(s_proj, results.size() * sizeof(Result));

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

} // namespace BI3
