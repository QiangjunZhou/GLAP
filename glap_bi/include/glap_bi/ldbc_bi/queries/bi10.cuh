#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI10
{
    using namespace BI;

    // Param - personId:ID|country:STRING|tagClass:STRING|minPathDistance:INT|maxPathDistance:INT
    struct Param
    {
        ID personId;
        String country;
        LongString tagClass;
        uint32_t minPathDistance; // 3
        uint32_t maxPathDistance; // 4
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-10" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID personId = std::stoll(fields[0]);
            String country = fields[1];
            LongString tagClass = fields[2];
            uint32_t minPathDistance = std::stoi(fields[3]);
            uint32_t maxPathDistance = std::stoi(fields[4]);
            params.emplace_back(Param{personId, country, tagClass, minPathDistance, maxPathDistance});
            return true;
        };
        if (!BI::readCSVFile(filename, processLine, 5))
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
        printf("%d-Parameter: %ld %s %s %d %d\n", pi,
               param.personId, param.country.c_str(), param.tagClass.c_str(),
               param.minPathDistance, param.maxPathDistance);
    }
}

/* Main function */
namespace BI10
{
    static const int LIMIT = 100;

    struct Result
    {
        ID personId;
        LongString tagName;
        uint32_t messageCount;

        /* operator< for sorting by
         * messageCount ↓
         * tag.name ↑
         * expertCandidatePerson.id ↑
         */
        bool operator<(const Result &other) const
        {
            if (messageCount != other.messageCount)
                return messageCount > other.messageCount;
            else if (tagName != other.tagName)
                return tagName < other.tagName;
            else
                return personId < other.personId;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%ld,%s,%u\n", result.personId, BI::csvEscape(result.tagName).c_str(), result.messageCount);
        }
        printf("\n");
    }

    /* BI10: Experts in social circle
     * description:
     * Given a Person startPerson with ID $personID,
     * find all other Persons (expertCandidatePerson) that live in a given $country
     * and are connected to the startPerson on a shortest path with length in
     * range [$minPathDistance, $maxPathDistance] through the knows relation.
     *
     * For each of these expertCandidatePerson nodes, retrieve all of their Messages
     * that contain at least one Tag belonging to a given $tagClass
     * (direct relation not transitive). For each Message, retrieve all of its Tags.
     *
     * Group the results by Persons and Tags, then count the Messages by
     * a certain Person having a certain Tag.
     */

}

namespace BI10
{
    using namespace GLAP;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // Composite key: (person, tag) – used as both input element and GroupBy key
    struct PersonTagPair
    {
        VID personVid;
        VID tagVid;

        __host__ __device__ bool operator==(const PersonTagPair &rhs) const
        {
            return personVid == rhs.personVid && tagVid == rhs.tagVid;
        }

        __host__ __device__ bool operator<(const PersonTagPair &rhs) const
        {
            if (personVid != rhs.personVid)
                return personVid < rhs.personVid;
            return tagVid < rhs.tagVid;
        }

        __host__ __device__ bool operator!=(const PersonTagPair &rhs) const
        {
            return !(*this == rhs);
        }

        struct hash
        {
            size_t operator()(const PersonTagPair &k) const noexcept
            {
                // Simple 64-bit mix, assuming VID is 32-bit
                return (static_cast<size_t>(k.personVid) << 32) ^
                       static_cast<size_t>(k.tagVid);
            }
        };
    };

    // Aggregated result before mapping to user-visible Result
    struct PersonTagAgg
    {
        VID personVid;
        VID tagVid;
        uint32_t messageCount;
    };

    // Flattened message->tag edge (post/comment)
    struct MsgTagEdge
    {
        VID msgVid;
        VID tagVid;
        uint8_t isPost; // 1 = post, 0 = comment
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> taggedPost;
        DeviceEdgeCSR<VID> taggedCmt;
        DeviceVector<VID> postCreator;
        DeviceVector<VID> cmtCreator;
        DeviceVector<MsgTagEdge> msgTagEdges;
        std::vector<MsgTagEdge> hostMsgTagEdges;

        GPU::StagingHandle staging;
        size_t stagedBytes = 0;
        VID postNum = 0;
        VID commentNum = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &taggedPostHost = graph.taggedPost;
            const auto &taggedCmtHost = graph.taggedCmt;
            const auto &postCreatorHost = graph.postCreator;
            const auto &cmtCreatorHost = graph.cmtCreator;
            const auto &postTagHost = graph.postTag;
            const auto &cmtTagHost = graph.cmtTag;

            postNum = graph.postNum;
            commentNum = graph.commentNum;

            hostMsgTagEdges.clear();
            hostMsgTagEdges.reserve(postTagHost.value.size() + cmtTagHost.value.size());
            for (VID p = 0; p < graph.postNum; ++p)
            {
                auto r = GLAP::CPU::GetRangeFromIndex(postTagHost, p);
                for (VID i = r.first; i < r.second; ++i)
                    hostMsgTagEdges.push_back(MsgTagEdge{p, postTagHost.value[i], 1});
            }
            for (VID c = 0; c < graph.commentNum; ++c)
            {
                auto r = GLAP::CPU::GetRangeFromIndex(cmtTagHost, c);
                for (VID i = r.first; i < r.second; ++i)
                    hostMsgTagEdges.push_back(MsgTagEdge{c, cmtTagHost.value[i], 0});
            }

            stagedBytes =
                taggedPostHost.offset.size() * sizeof(uint32_t) + taggedPostHost.value.size() * sizeof(VID) +
                taggedCmtHost.offset.size() * sizeof(uint32_t) + taggedCmtHost.value.size() * sizeof(VID) +
                postCreatorHost.size() * sizeof(VID) +
                cmtCreatorHost.size() * sizeof(VID) +
                hostMsgTagEdges.size() * sizeof(MsgTagEdge);

            staging.begin(stageStream, stagedBytes);

            taggedPost.copyFromHost(taggedPostHost.offset, taggedPostHost.value, stageStream);
            taggedCmt.copyFromHost(taggedCmtHost.offset, taggedCmtHost.value, stageStream);
            postCreator.copyFromHost(postCreatorHost, stageStream);
            cmtCreator.copyFromHost(cmtCreatorHost, stageStream);
            msgTagEdges.copyFromHost(hostMsgTagEdges, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            taggedPost.free(stream);
            taggedCmt.free(stream);
            postCreator.free(stream);
            cmtCreator.free(stream);
            msgTagEdges.free(stream);
            staging.release(stream);
            stagedBytes = 0;
            postNum = 0;
            commentNum = 0;
            hostMsgTagEdges.clear();
            hostMsgTagEdges.shrink_to_fit();
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<uint8_t> candidateMask;
        DeviceVector<uint8_t> postHasClassTag;
        DeviceVector<uint8_t> cmtHasClassTag;
        DeviceVector<MsgTagEdge> filteredEdges;
        DeviceVector<PersonTagPair> personTagPairs;
        DeviceVector<PersonTagAgg> aggBuf;

        void release(cudaStream_t stream = 0)
        {
            candidateMask.free(stream);
            postHasClassTag.free(stream);
            cmtHasClassTag.free(stream);
            filteredEdges.free(stream);
            personTagPairs.free(stream);
            aggBuf.free(stream);
        }
    };

    // Multi-hop BFS from start_vid
    // Produces candidateMask[v] = 1 iff the shortest path from start_vid to v
    // has length within [minDist, maxDist] (ignoring country / tag constraints)
    static inline void bfs3to4CandidatesCPU(
        VID start_vid,
        const EdgePack &knowsLg,
        const EdgePack &knowsSm,
        uint32_t personNum,
        uint32_t minDist,
        uint32_t maxDist,
        std::vector<uint8_t> &candidateMask)
    {
        using namespace GLAP::CPU;

        std::vector<uint8_t> visited(personNum, 0);
        std::vector<uint8_t> frontier(personNum, 0);
        std::vector<uint8_t> nextFrontier(personNum, 0);

        visited[start_vid] = 1;
        frontier[start_vid] = 1;

        auto oneHop = [&](const EdgePack &knows, bool markVisited)
        {
            // Expand from all vertices where frontier[src] == 1
            auto neighbors = CPU::TraversalEdges(
                knows,
                0, personNum,
                [&](VID src)
                {
                    return frontier[src] != 0;
                },
                [&](VID dst)
                {
                    return !visited[dst];
                },
                [](VID, VID dst)
                {
                    return dst;
                },
                knows.value.size());

            for (auto dst : neighbors)
            {
                nextFrontier[dst] = 1;
                if (markVisited)
                    visited[dst] = 1;
            }
        };

        candidateMask.assign(personNum, 0);

        for (uint32_t depth = 1; depth <= maxDist; ++depth)
        {
            std::fill(nextFrontier.begin(), nextFrontier.end(), 0);
            oneHop(knowsLg, true);
            oneHop(knowsSm, true);
            if (depth >= minDist && depth <= maxDist)
            {
                for (VID v = 0; v < personNum; ++v)
                    if (nextFrontier[v])
                        candidateMask[v] = 1;
            }
            frontier.swap(nextFrontier);
        }
    }

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        std::vector<uint8_t> candidateMask;
        std::vector<uint8_t> postHasClassTag;
        std::vector<uint8_t> cmtHasClassTag;
        std::vector<MsgTagEdge> filteredEdges;
        std::vector<PersonTagPair> personTagPairs;
        std::vector<PersonTagAgg> aggResults;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto &postTag = graph.postTag;
        auto &cmtTag = graph.cmtTag;
        if (cfg.pool_optimization)
        {
            const size_t max_edges = static_cast<size_t>(postTag.value.size() + cmtTag.value.size());
            size_t coarse_in = max_edges * sizeof(MsgTagEdge);
            size_t coarse_peak = coarse_in + max_edges * (sizeof(uint32_t) * 2 + sizeof(PersonTagAgg));
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(coarse_peak, coarse_in);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        runtime.gpuStage.launch(graph, stageStream);
        runtime.candidateMask.assign(graph.personNum, 0);
        runtime.postHasClassTag.assign(graph.postNum, 0);
        runtime.cmtHasClassTag.assign(graph.commentNum, 0);
    }

    inline void releaseRuntime(Runtime &runtime)
    {
        if (runtime.streams == nullptr)
        {
            return;
        }

        auto defaultStream = runtime.streams->get_default_stream();
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        runtime.gpuBuf.release(defaultStream);
        runtime.gpuStage.release(stageStream);
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        using namespace GLAP;
        using namespace GLAP::CPU;
        using namespace GLAP::GPU;
        using namespace GLAP::Hybrid;
        using namespace BI;

        auto &tagClassMap = graph.tagClassMap;
        auto &tagClassTag = graph.tagClassTag;
        auto &tag = graph.tag;

        auto &placeMap = graph.placeMap;
        auto &cnCity = graph.cntyCity;
        auto &cityPerson = graph.cityPerson;

        auto &personNum = graph.personNum;
        auto &personID2VID = graph.personID2VID;
        auto &person = graph.person;
        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        auto &postTag = graph.postTag;
        auto &cmtTag = graph.cmtTag;

        auto &streams = *runtime.streams;
        auto defaultStream = streams.get_default_stream();

        double comp_time_start = timestamp();
        double mem_time = 0.0;
        auto &candidateMask = runtime.candidateMask;
        auto &postHasClassTag = runtime.postHasClassTag;
        auto &cmtHasClassTag = runtime.cmtHasClassTag;
        auto &filteredEdges = runtime.filteredEdges;
        auto &personTagPairs = runtime.personTagPairs;
        auto &aggResults = runtime.aggResults;
        auto &gpuBuf = runtime.gpuBuf;
        auto &gpuStage = runtime.gpuStage;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];

            // Resolve IDs
            VID startPersonVid = personID2VID.at(param.personId);
            VID cn_vid = placeMap.at(param.country);
            VID tagClass_vid = tagClassMap.at(param.tagClass);

            // Persons in the given country
            VID start_city = cnCity.offset[cn_vid];
            VID end_city = cnCity.offset[cn_vid + 1];
            VID start_person = cityPerson.offset[start_city];
            VID end_person = cityPerson.offset[end_city];

            // Tags belonging to the given tagClass
            VID start_tag = tagClassTag.offset[tagClass_vid];
            VID end_tag = tagClassTag.offset[tagClass_vid + 1];

            // BFS on knows to get candidate persons with shortest path length in [min,max]
            bfs3to4CandidatesCPU(startPersonVid, knowsLg, knowsSm, personNum,
                                 param.minPathDistance, param.maxPathDistance, candidateMask);

            // Restrict candidates to persons living in the country
            for (VID v = 0; v < personNum; ++v)
            {
                if (!candidateMask[v])
                    continue;
                if (v < start_person || v >= end_person)
                    candidateMask[v] = 0;
            }

            bool hasCandidate = false;
            for (auto c : candidateMask)
                if (c)
                {
                    hasCandidate = true;
                    break;
                }

            if (!hasCandidate)
            {
                // Early exit: no expert candidates
                printParam(pi, param);
                std::vector<Result> empty;
                printResults(empty);
                continue;
            }

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::Filter,
                OperationType::Projection,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::Projection,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            const size_t tag_range = (start_tag < end_tag) ? static_cast<size_t>(end_tag - start_tag) : 0;
            size_t tagged_post_edges = 0;
            size_t tagged_cmt_edges = 0;
            if (tag_range > 0)
            {
                tagged_post_edges = static_cast<size_t>(graph.taggedPost.offset[end_tag] - graph.taggedPost.offset[start_tag]);
                tagged_cmt_edges = static_cast<size_t>(graph.taggedCmt.offset[end_tag] - graph.taggedCmt.offset[start_tag]);
            }
            const size_t traversal_edges = tagged_post_edges > tagged_cmt_edges ? tagged_post_edges : tagged_cmt_edges;
            infos[0].src = tag_range;
            infos[0].edges = traversal_edges;
            infos[0].atomic_process = false;
            attachStagingProbe(infos[0], gpuStage.staging, (postTag.value.size() + cmtTag.value.size()) * sizeof(PersonTagAgg),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec frontPart{{0, 1, 2, 3, 4}, gpuStage.stagedBytes + static_cast<size_t>(postTag.value.size() + cmtTag.value.size()) * sizeof(PersonTagAgg), DataComplexity::Simple};

            attachStagingProbe(infos[5], gpuStage.staging, (postTag.value.size() + cmtTag.value.size()) * sizeof(PersonTagAgg),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec tailPart{{5, 6}, gpuStage.stagedBytes + static_cast<size_t>(LIMIT) * sizeof(Result), DataComplexity::Complex};

            DynamicScheduler dynSched(scheduler, plan, infos, {frontPart, tailPart});

            auto s_front = dynSched.decideNext();

            aggResults.clear();

            if (s_front.backend == Backend::GPU)
            {
                if (s_front.waitBeforeExecute && s_front.waitFn)
                    s_front.waitFn();

                auto defaultHandle = streams.at(0);
                auto postHandle = streams.next();
                auto cmtHandle = streams.next();
                auto postStream = postHandle.stream;
                auto cmtStream = cmtHandle.stream;

                streams.wait_on(postHandle, gpuStage.staging.readyEvent);
                streams.wait_on(cmtHandle, gpuStage.staging.readyEvent);

                const uint32_t tagRange = (start_tag < end_tag) ? (end_tag - start_tag) : 0;
                if (tagRange > 0)
                {
                    gpuBuf.candidateMask.copyFromHost(candidateMask, defaultStream);

                    gpuBuf.postHasClassTag.resize(gpuStage.postNum, defaultStream);
                    gpuBuf.cmtHasClassTag.resize(gpuStage.commentNum, defaultStream);
                    cudaMemsetAsync(gpuBuf.postHasClassTag.data, 0, gpuStage.postNum * sizeof(uint8_t), defaultStream);
                    cudaMemsetAsync(gpuBuf.cmtHasClassTag.data, 0, gpuStage.commentNum * sizeof(uint8_t), defaultStream);

                    auto initReady = streams.record_event(defaultHandle);
                    streams.wait_on(postHandle, initReady);
                    streams.wait_on(cmtHandle, initReady);

                    auto postProcess = [mask = gpuBuf.postHasClassTag.data,
                                        cand = gpuBuf.candidateMask.data,
                                        owner = gpuStage.postCreator.data] __device__(uint32_t, VID postVid)
                    {
                        if (cand[owner[postVid]])
                            mask[postVid] = 1;
                    };

                    auto cmtProcess = [mask = gpuBuf.cmtHasClassTag.data,
                                       cand = gpuBuf.candidateMask.data,
                                       owner = gpuStage.cmtCreator.data] __device__(uint32_t, VID cmtVid)
                    {
                        if (cand[owner[cmtVid]])
                            mask[cmtVid] = 1;
                    };

                    GPU::TraversalEdges<VID>(
                        gpuStage.taggedPost,
                        start_tag,
                        tagRange,
                        0,
                        gpuStage.taggedPost.dst.size(),
                        GPU::NullFilter{},
                        GPU::NullFilter{},
                        postProcess,
                        postStream);

                    GPU::TraversalEdges<VID>(
                        gpuStage.taggedCmt,
                        start_tag,
                        tagRange,
                        0,
                        gpuStage.taggedCmt.dst.size(),
                        GPU::NullFilter{},
                        GPU::NullFilter{},
                        cmtProcess,
                        cmtStream);

                    auto postReady = streams.record_event(postHandle);
                    auto cmtReady = streams.record_event(cmtHandle);
                    streams.wait_on(defaultHandle, postReady);
                    streams.wait_on(defaultHandle, cmtReady);

                    auto edgePred = [postMask = gpuBuf.postHasClassTag.data,
                                     cmtMask = gpuBuf.cmtHasClassTag.data,
                                     postOwner = gpuStage.postCreator.data,
                                     cmtOwner = gpuStage.cmtCreator.data,
                                     cand = gpuBuf.candidateMask.data,
                                     postNumDev = gpuStage.postNum,
                                     cmtNumDev = gpuStage.commentNum,
                                     personNumDev = personNum] __device__(const MsgTagEdge &e)
                    {
                        if (e.isPost)
                        {
                            if (e.msgVid >= postNumDev)
                                return false;
                            VID pid = postOwner[e.msgVid];
                            if (pid >= personNumDev)
                                return false;
                            return postMask[e.msgVid] && cand[pid];
                        }
                        if (e.msgVid >= cmtNumDev)
                            return false;
                        VID pid = cmtOwner[e.msgVid];
                        if (pid >= personNumDev)
                            return false;
                        return cmtMask[e.msgVid] && cand[pid];
                    };

                    GPU::Filter(gpuStage.msgTagEdges, edgePred, gpuBuf.filteredEdges, defaultStream);
                    cudaStreamSynchronize(defaultStream);

                    if (gpuBuf.filteredEdges.size() > 0)
                    {
                        auto selector = [edges = gpuBuf.filteredEdges.data,
                                         postOwner = gpuStage.postCreator.data,
                                         cmtOwner = gpuStage.cmtCreator.data] __device__(uint32_t idx) -> PersonTagPair
                        {
                            const auto &e = edges[idx];
                            VID pid = e.isPost ? postOwner[e.msgVid] : cmtOwner[e.msgVid];
                            return PersonTagPair{pid, e.tagVid};
                        };

                        GPU::Projection<PersonTagPair>(gpuBuf.filteredEdges.size(), selector, gpuBuf.personTagPairs, defaultStream);

                        auto keySelector = [] __device__(const PersonTagPair &p) -> PersonTagPair
                        { return p; };

                        auto groups = GPU::GroupBy<PersonTagPair, PersonTagPair>(gpuBuf.personTagPairs, keySelector, defaultStream);

                        auto deviceAgg = GPU::makeAggregator(
                            [] __device__(PersonTagPair key,
                                          const PersonTagPair *,
                                          uint32_t n)
                            {
                                PersonTagAgg out;
                                out.personVid = key.personVid;
                                out.tagVid = key.tagVid;
                                out.messageCount = n;
                                return out;
                            });

                        gpuBuf.aggBuf.free(defaultStream);
                        gpuBuf.aggBuf = GPU::Aggregate<PersonTagPair, PersonTagPair, PersonTagAgg>(groups, deviceAgg, defaultStream);

                        gpuBuf.aggBuf.copyToHost(aggResults, defaultStream);
                        cudaStreamSynchronize(defaultStream);

                        groups.free(defaultStream);
                    }
                }
            }
            else
            {
                std::fill(postHasClassTag.begin(), postHasClassTag.end(), 0);
                std::fill(cmtHasClassTag.begin(), cmtHasClassTag.end(), 0);

                // Mark posts/comments that have at least one tag in the class and belong to candidate persons
                auto postsWithClass = CPU::TraversalEdges(
                    graph.taggedPost,
                    start_tag,
                    end_tag,
                    [](VID)
                    { return true; },
                    [&](VID postVid)
                    { return candidateMask[graph.postCreator[postVid]] != 0; },
                    [](VID, VID postVid)
                    { return postVid; },
                    graph.postNum);

                auto cmtsWithClass = CPU::TraversalEdges(
                    graph.taggedCmt,
                    start_tag,
                    end_tag,
                    [](VID)
                    { return true; },
                    [&](VID cmtVid)
                    { return candidateMask[graph.cmtCreator[cmtVid]] != 0; },
                    [](VID, VID cmtVid)
                    { return cmtVid; },
                    graph.commentNum);

                for (auto p : postsWithClass)
                    postHasClassTag[p] = 1;
                for (auto c : cmtsWithClass)
                    cmtHasClassTag[c] = 1;

                filteredEdges = CPU::Filter<MsgTagEdge>(
                    gpuStage.hostMsgTagEdges,
                    [&](const MsgTagEdge &e)
                    {
                        if (e.isPost)
                            return postHasClassTag[e.msgVid] && candidateMask[graph.postCreator[e.msgVid]];
                        return cmtHasClassTag[e.msgVid] && candidateMask[graph.cmtCreator[e.msgVid]];
                    });

                if (!filteredEdges.empty())
                {
                    personTagPairs = CPU::Projection<PersonTagPair>(
                        static_cast<uint32_t>(filteredEdges.size()),
                        [&](uint32_t idx) -> PersonTagPair
                        {
                            const auto &e = filteredEdges[idx];
                            VID pid = e.isPost ? graph.postCreator[e.msgVid] : graph.cmtCreator[e.msgVid];
                            return PersonTagPair{pid, e.tagVid};
                        });

                    if (!personTagPairs.empty())
                    {
                        auto groups =
                            CPU::GroupBy<PersonTagPair, PersonTagPair, PersonTagPair::hash>(
                                personTagPairs,
                                [](const PersonTagPair &p)
                                {
                                    return p; // key = (person, tag)
                                });

                        aggResults = CPU::Aggregate<decltype(groups), PersonTagAgg>(
                            groups,
                            [](const PersonTagPair &key,
                               const std::vector<PersonTagPair> &bucket) -> PersonTagAgg
                            {
                                return PersonTagAgg{
                                    key.personVid,
                                    key.tagVid,
                                    static_cast<uint32_t>(bucket.size()) // #messages
                                };
                            });
                    }
                }
            }

            // Projection + TopK -> Result (CPU for string handling)
            dynSched.commit(s_front, aggResults.size() * sizeof(PersonTagAgg));
            auto s_tail = dynSched.decideNext();

            std::vector<Result> projected;
            projected = CPU::Projection<Result>(
                static_cast<uint32_t>(aggResults.size()),
                [&](uint32_t i) -> Result
                {
                    const auto &agg = aggResults[i];
                    ID pid = person.id[agg.personVid];
                    LongString tname = tag.name.getStr(agg.tagVid);
                    return Result{pid, tname, agg.messageCount};
                });

            std::vector<Result> topResults;
            {
                topResults = CPU::TopK<Result>(projected, LIMIT);
            }

            dynSched.commit(s_tail, topResults.size() * sizeof(Result));

            printParam(pi, param);
            printResults(topResults);
        }

        double comp_time_end = timestamp();
        return (comp_time_end - comp_time_start) - mem_time;
    }

    inline double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params)
    {
        Runtime runtime;
        initRuntime(cfg, graph, runtime);
        double elapsed = hybrid_exec(cfg, scheduler, graph, params, runtime);
        releaseRuntime(runtime);
        return elapsed;
    }
} // namespace BI10
