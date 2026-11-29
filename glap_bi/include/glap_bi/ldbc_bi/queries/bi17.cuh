#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI17
{
    using namespace BI;

    // Param - tag:STRING|delta:INT
    struct Param
    {
        LongString tag;
        uint32_t delta;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-17" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString tag = fields[0];
            uint32_t delta = std::stoi(fields[1]);
            params.emplace_back(Param{tag, delta});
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
        printf("%d-Parameter: %s %d\n", pi, param.tag.c_str(), param.delta);
    }
}

/* Main function */
namespace BI17
{

    static const int LIMIT = 10;

    struct Result
    {
        ID personId;
        uint32_t messageCount;

        /* operator< for sorting by
         * messageCount ↓
         * person.id ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (messageCount != other.messageCount)
                return messageCount > other.messageCount;
            else
                return personId < other.personId;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu,%u\n", result.personId, result.messageCount);
        }
        printf("\n");
    }

    /* BI17: Information propagation analysis
     * description:
     * This query aims to identify instances of “information propagation”
     * when a Person (person1) submits a Message (message1) with a given $tag to a Forum (forum1).
     * This is read by other members of forum1, Persons person2 and person3 (who must be different Persons).
     * Some time later (specified by the $delta parameter), these persons have a discussion with
     * the same $tag in a different Forum (forum2) where person1 is not a member.
     * The discussion consists of a Message (message2)  by person2
     * and a direct reply Comment (comment) by person3.
     *
     * Return IDs of person1 with the number of interactions their Messages (might have) caused.
     */

}

namespace BI17
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // A single (person1, msg2) pair
    struct PersonMsgPair
    {
        VID personVid{0};
        VID msgVid{0};
    };

    struct MsgRecord
    {
        VID msgVid{0};
        VID personVid{0};
        VID forumVid{0};
        DateTime creationDate{0};
        uint8_t isComment{0};
    };

    struct Window
    {
        VID personVid{0};
        VID forumVid{0};
        DateTime startDate{0};
    };

    __host__ __device__ inline uint64_t encodePairKey(VID person, VID msg)
    {
        return (static_cast<uint64_t>(person) << 32) | static_cast<uint64_t>(msg);
    }

    __host__ __device__ inline uint64_t encodeForumKey(VID person, VID forum)
    {
        return (static_cast<uint64_t>(person) << 32) | static_cast<uint64_t>(forum);
    }

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> taggedPost;
        DeviceEdgeCSR<VID> taggedCmt;
        DeviceEdgeCSR<VID> forumPerson;
        DeviceEdgeCSR<VID> cmtTag;

        DeviceArray<VID> postCreator;
        DeviceArray<VID> cmtCreator;
        DeviceArray<VID> postForum;
        DeviceArray<VID> cmtForum;
        DeviceVector<DateTime> postDate;
        DeviceVector<DateTime> cmtDate;
        RangeNumMapCUDA postCmt;
        RangeNumMapCUDA cmtSubCmt;
        DeviceVector<ID> personIds;

        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &post = graph.post;
            const auto &comment = graph.comment;

            stagedBytes =
                (graph.taggedPost.offset.size() + graph.taggedCmt.offset.size() + graph.forumPerson.offset.size() + graph.cmtTag.offset.size()) * sizeof(uint32_t) +
                (graph.taggedPost.value.size() + graph.taggedCmt.value.size() + graph.forumPerson.value.size() + graph.cmtTag.value.size()) * sizeof(VID) +
                (graph.postCreator.size() + graph.cmtCreator.size() + graph.postForum.size() + graph.cmtForum.size()) * sizeof(VID) +
                (post.creationDate.size() + comment.creationDate.size()) * sizeof(DateTime) +
                (graph.postCmt.offset.size() + graph.cmtSubCmt.offset.size() + graph.postCmt.num.size() + graph.cmtSubCmt.num.size()) * sizeof(VID) +
                graph.person.id.size() * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            taggedPost.copyFromHost(graph.taggedPost.offset, graph.taggedPost.value, stageStream);
            taggedCmt.copyFromHost(graph.taggedCmt.offset, graph.taggedCmt.value, stageStream);
            forumPerson.copyFromHost(graph.forumPerson.offset, graph.forumPerson.value, stageStream);
            cmtTag.copyFromHost(graph.cmtTag.offset, graph.cmtTag.value, stageStream);

            postCreator.copyFromHost(graph.postCreator, stageStream);
            cmtCreator.copyFromHost(graph.cmtCreator, stageStream);
            postForum.copyFromHost(graph.postForum, stageStream);
            cmtForum.copyFromHost(graph.cmtForum, stageStream);
            postDate.copyFromHost(post.creationDate, stageStream);
            cmtDate.copyFromHost(comment.creationDate, stageStream);
            postCmt.copyFromHost(graph.postCmt, graph.postNum, stageStream);
            cmtSubCmt.copyFromHost(graph.cmtSubCmt, graph.commentNum, stageStream);
            personIds.copyFromHost(graph.person.id, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            taggedPost.free(stream);
            taggedCmt.free(stream);
            forumPerson.free(stream);
            cmtTag.free(stream);
            postCreator.free(stream);
            cmtCreator.free(stream);
            postForum.free(stream);
            cmtForum.free(stream);
            postDate.free(stream);
            cmtDate.free(stream);
            postCmt.free(stream);
            cmtSubCmt.free(stream);
            personIds.free(stream);
            staging.release(stream);
            stagedBytes = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<PersonMsgPair> pairs;
        DeviceVector<PersonMsgPair> uniquePairs;
        DeviceVector<Result> personResults;

        void release(cudaStream_t stream = 0)
        {
            pairs.free(stream);
            uniquePairs.free(stream);
            personResults.free(stream);
        }
    };

    struct HostReusableBuffers
    {
        std::vector<MsgRecord> taggedMsgs;
        std::vector<Window> windows;
        std::vector<PersonMsgPair> pairs;
        std::vector<PersonMsgPair> uniquePairs;
        std::vector<Result> personResults;

        void reset()
        {
            taggedMsgs.clear();
            windows.clear();
            pairs.clear();
            uniquePairs.clear();
            personResults.clear();
        }
    };

    inline bool forumHasMember(VID forum, const EdgePack &forumMember, VID person)
    {
        auto start = forumMember.offset[forum];
        auto end = forumMember.offset[forum + 1];
        for (auto member_i = start; member_i < end; member_i++)
        {
            if (forumMember.value[member_i] == person)
            {
                return true;
            }
        }
        return false;
    }

    inline bool cmtHasTag(VID cmt, const EdgePack &cmtTag, VID tag)
    {
        auto start = cmtTag.offset[cmt];
        auto end = cmtTag.offset[cmt + 1];
        for (auto tag_i = start; tag_i < end; tag_i++)
        {
            if (cmtTag.value[tag_i] == tag)
            {
                return true;
            }
        }
        return false;
    }

    inline bool checkMsg2Cmt(VID msgVid, RangeNumMap &msgCmt, uint32_t msgIsCmt, const Graph &graph,
                             VID tag, VID person1, VID forum1, VID person3)
    {
        const auto &cmtCreator = graph.cmtCreator;
        const auto &forumPerson = graph.forumPerson;

        VID cmt_idx;
        VID cmt_start;
        VID cmt_end;
        if (msgCmt.getMapValue(msgVid, cmt_idx))
        {
            cmt_start = msgCmt.offset[cmt_idx + msgIsCmt];
            cmt_end = cmt_start + msgCmt.num[cmt_idx];
            for (auto cmt_vid = cmt_start; cmt_vid < cmt_end; cmt_vid++)
            {
                auto person2 = cmtCreator[cmt_vid];
                if (person2 == person3)
                    continue;
                if (!forumHasMember(forum1, forumPerson, person2))
                    continue;
                if (!cmtHasTag(cmt_vid, graph.cmtTag, tag))
                    continue;
                return true;
            }
        }
        return false;
    }

    inline void collectTaggedMessagesCPU(VID tag, const Graph &graph, std::vector<MsgRecord> &out)
    {
        const auto alwaysTrue = [](uint32_t)
        { return true; };

        auto postProc = [&](uint32_t, uint32_t msgVid)
        {
            return MsgRecord{
                msgVid,
                graph.postCreator[msgVid],
                graph.postForum[msgVid],
                graph.post.creationDate[msgVid],
                0};
        };

        auto cmtProc = [&](uint32_t, uint32_t msgVid)
        {
            return MsgRecord{
                msgVid,
                graph.cmtCreator[msgVid],
                graph.cmtForum[msgVid],
                graph.comment.creationDate[msgVid],
                1};
        };

        auto posts = CPU::TraversalEdges(
            graph.taggedPost,
            tag, tag + 1,
            alwaysTrue, alwaysTrue,
            postProc,
            graph.taggedPost.value.size());

        auto cmts = CPU::TraversalEdges(
            graph.taggedCmt,
            tag, tag + 1,
            alwaysTrue, alwaysTrue,
            cmtProc,
            graph.taggedCmt.value.size());

        out.reserve(posts.size() + cmts.size());
        out.insert(out.end(), posts.begin(), posts.end());
        out.insert(out.end(), cmts.begin(), cmts.end());
    }

    inline void buildEarliestWindows(const std::vector<MsgRecord> &taggedMsgs, uint32_t deltaHours, std::vector<Window> &windows)
    {
        if (taggedMsgs.empty())
            return;

        auto keySelector = [](const MsgRecord &m)
        {
            return encodeForumKey(m.personVid, m.forumVid);
        };

        auto groups = CPU::GroupBy<uint64_t, MsgRecord, std::hash<uint64_t>>(taggedMsgs, keySelector);

        windows = CPU::Aggregate<decltype(groups), Window>(
            groups,
            [deltaHours](const uint64_t &key, const std::vector<MsgRecord> &group) -> Window
            {
                auto minIt = std::min_element(
                    group.begin(), group.end(),
                    [](const MsgRecord &a, const MsgRecord &b)
                    { return a.creationDate < b.creationDate; });
                return Window{
                    static_cast<VID>(key >> 32),
                    static_cast<VID>(key & 0xffffffffu),
                    addHours(minIt->creationDate, deltaHours)};
            });
    }

    inline void collectPairsCPU(const std::vector<Window> &windows, VID tag, Graph &graph, std::vector<PersonMsgPair> &pairs)
    {
        const auto alwaysTrue = [](uint32_t)
        { return true; };

        for (const auto &w : windows)
        {
            auto postFilter = [&](uint32_t postVid)
            {
                const auto date = graph.post.creationDate[postVid];
                if (date <= w.startDate)
                    return false;
                auto forum2 = graph.postForum[postVid];
                if (forum2 == w.forumVid)
                    return false;
                if (forumHasMember(forum2, graph.forumPerson, w.personVid))
                    return false;
                auto author = graph.postCreator[postVid];
                if (!forumHasMember(w.forumVid, graph.forumPerson, author))
                    return false;
                return checkMsg2Cmt(postVid, graph.postCmt, 0, graph, tag, w.personVid, w.forumVid, author);
            };

            auto cmtFilter = [&](uint32_t cmtVid)
            {
                const auto date = graph.comment.creationDate[cmtVid];
                if (date <= w.startDate)
                    return false;
                auto forum2 = graph.cmtForum[cmtVid];
                if (forum2 == w.forumVid)
                    return false;
                if (forumHasMember(forum2, graph.forumPerson, w.personVid))
                    return false;
                auto author = graph.cmtCreator[cmtVid];
                if (!forumHasMember(w.forumVid, graph.forumPerson, author))
                    return false;
                return checkMsg2Cmt(cmtVid, graph.cmtSubCmt, 1, graph, tag, w.personVid, w.forumVid, author);
            };

            auto collect = [&](uint32_t, uint32_t msgVid)
            { return PersonMsgPair{w.personVid, msgVid}; };

            auto postPairs = CPU::TraversalEdges(
                graph.taggedPost,
                tag, tag + 1,
                alwaysTrue, postFilter,
                collect,
                graph.taggedPost.value.size());

            auto cmtPairs = CPU::TraversalEdges(
                graph.taggedCmt,
                tag, tag + 1,
                alwaysTrue, cmtFilter,
                collect,
                graph.taggedCmt.value.size());

            pairs.insert(pairs.end(), postPairs.begin(), postPairs.end());
            pairs.insert(pairs.end(), cmtPairs.begin(), cmtPairs.end());
        }
    }

    struct GpuPairAggregator
    {
        __device__ PersonMsgPair operator()(uint64_t key,
                                            const PersonMsgPair *,
                                            uint32_t) const
        {
            return PersonMsgPair{
                static_cast<VID>(key >> 32),
                static_cast<VID>(key & 0xffffffffu)};
        }
    };

    struct GpuResultAggregator
    {
        const ID *personIds;
        __device__ Result operator()(VID personVid,
                                     const PersonMsgPair *,
                                     uint32_t size) const
        {
            return Result{
                personIds[personVid],
                static_cast<uint32_t>(size)};
        }
    };

    struct Runtime
    {
        std::unique_ptr<GPU::StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        HostReusableBuffers hostBuf;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        // auto personNum = graph.personNum;
        size_t graphInputBytes =
            (graph.taggedPost.offset.size() + graph.taggedCmt.offset.size() + graph.forumPerson.offset.size() + graph.cmtTag.offset.size()) * sizeof(uint32_t) +
            (graph.taggedPost.value.size() + graph.taggedCmt.value.size() + graph.forumPerson.value.size() + graph.cmtTag.value.size()) * sizeof(VID) +
            (graph.postCreator.size() + graph.cmtCreator.size() + graph.postForum.size() + graph.cmtForum.size()) * sizeof(VID) +
            (graph.post.creationDate.size() + graph.comment.creationDate.size()) * sizeof(DateTime) +
            (graph.postCmt.offset.size() + graph.cmtSubCmt.offset.size() + graph.postCmt.num.size() + graph.cmtSubCmt.num.size()) * sizeof(VID) +
            graph.person.id.size() * sizeof(ID);

        if (cfg.pool_optimization)
        {
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(graphInputBytes * 2, graphInputBytes);
            GPU::HostMemPool::Instance().useCustomPool(0);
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
        auto &tagMap = graph.tagMap;
        auto &person = graph.person;
        auto personNum = graph.personNum;

        double comp_time_start = timestamp();
        double mem_time = 0.0;
        size_t graphInputBytes =
            (graph.taggedPost.offset.size() + graph.taggedCmt.offset.size() + graph.forumPerson.offset.size() + graph.cmtTag.offset.size()) * sizeof(uint32_t) +
            (graph.taggedPost.value.size() + graph.taggedCmt.value.size() + graph.forumPerson.value.size() + graph.cmtTag.value.size()) * sizeof(VID) +
            (graph.postCreator.size() + graph.cmtCreator.size() + graph.postForum.size() + graph.cmtForum.size()) * sizeof(VID) +
            (graph.post.creationDate.size() + graph.comment.creationDate.size()) * sizeof(DateTime) +
            (graph.postCmt.offset.size() + graph.cmtSubCmt.offset.size() + graph.postCmt.num.size() + graph.cmtSubCmt.num.size()) * sizeof(VID) +
            person.id.size() * sizeof(ID);

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const auto tag = tagMap[param.tag];
            const uint32_t delta = param.delta;

            hostBuf.reset();

            collectTaggedMessagesCPU(tag, graph, hostBuf.taggedMsgs);
            if (hostBuf.taggedMsgs.empty())
            {
                printParam(pi, param);
                printResults(hostBuf.personResults);
                continue;
            }

            buildEarliestWindows(hostBuf.taggedMsgs, delta, hostBuf.windows);
            if (hostBuf.windows.empty())
            {
                printParam(pi, param);
                printResults(hostBuf.personResults);
                continue;
            }

            collectPairsCPU(hostBuf.windows, tag, graph, hostBuf.pairs);
            size_t pairBytes = hostBuf.pairs.size() * sizeof(PersonMsgPair);

            std::vector<OperationType> plan = {
                OperationType::Traversal, // collect pairs
                OperationType::GroupBy,   // dedup key
                OperationType::Aggregate, // unique pairs
                OperationType::GroupBy,   // by person
                OperationType::Aggregate, // counts
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            infos[0] = ScheduleInfo(pairBytes + graphInputBytes, OperationType::Traversal, DataComplexity::Complex, Backend::CPU, true);
            // const size_t window_count = hostBuf.windows.size();
            // const size_t post_edges =
            //     static_cast<size_t>(graph.taggedPost.offset[tag + 1] - graph.taggedPost.offset[tag]);
            // const size_t cmt_edges =
            //     static_cast<size_t>(graph.taggedCmt.offset[tag + 1] - graph.taggedCmt.offset[tag]);
            // const size_t per_window_edges = post_edges > cmt_edges ? post_edges : cmt_edges;
            // infos[0].src = window_count;
            // infos[0].edges = per_window_edges * window_count;
            // infos[0].atomic_process = false;

            // infos[1] = ScheduleInfo(pairBytes + graphInputBytes, OperationType::GroupBy, DataComplexity::Complex);
            attachStagingProbe(infos[1], gpuStage.staging, pairBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipe1{{1, 2}, pairBytes + graphInputBytes, DataComplexity::Simple};

            // infos[3] = ScheduleInfo(pairBytes + graphInputBytes, OperationType::GroupBy, DataComplexity::Simple);
            attachStagingProbe(infos[3], gpuStage.staging, personNum * sizeof(Result), static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipe2{{3, 4}, pairBytes + graphInputBytes, DataComplexity::Simple};

            infos[5] = ScheduleInfo(personNum * sizeof(Result) + graphInputBytes, OperationType::TopK, DataComplexity::Simple);
            attachStagingProbe(infos[5], gpuStage.staging, LIMIT * sizeof(Result), static_cast<double>(cfg.copy_speed), defaultStream);

            DynamicScheduler dynSched(scheduler, plan, infos, {pipe1, pipe2});

            // Step 0: traversal (pairs already collected on CPU)
            auto s_pairs = dynSched.decideNext();
            dynSched.commit(s_pairs, pairBytes);

            // Step 1-2: deduplicate pairs
            auto s_dedup = dynSched.decideNext();
            Backend dedupBackend = s_dedup.backend;

            bool uniqueOnDevice = false;
            bool uniqueOnHost = false;
            size_t uniqueBytes = 0;

            if (hostBuf.pairs.empty())
            {
                hostBuf.uniquePairs.clear();
                uniqueOnHost = true;
            }
            else if (dedupBackend == Backend::GPU)
            {
                if (s_dedup.waitBeforeExecute && s_dedup.waitFn)
                    s_dedup.waitFn();

                gpuBuf.pairs.copyFromHost(hostBuf.pairs, defaultStream);

                auto keySelector = GPU::makeSelector([] __device__(const PersonMsgPair &p)
                                                     { return encodePairKey(p.personVid, p.msgVid); });

                auto groups = GPU::GroupBy<uint64_t, PersonMsgPair>(gpuBuf.pairs, keySelector, defaultStream);

                gpuBuf.uniquePairs.free(defaultStream);
                gpuBuf.uniquePairs = GPU::Aggregate<uint64_t, PersonMsgPair, PersonMsgPair>(
                    groups,
                    GpuPairAggregator{},
                    defaultStream);

                uniqueOnDevice = gpuBuf.uniquePairs.size() > 0;
                uniqueBytes = gpuBuf.uniquePairs.size() * sizeof(PersonMsgPair);

                gpuBuf.uniquePairs.copyToHost(hostBuf.uniquePairs, defaultStream);
                cudaStreamSynchronize(defaultStream);
                uniqueOnHost = true;

                groups.free(defaultStream);
            }
            else
            {
                auto groups = CPU::GroupBy<uint64_t, PersonMsgPair, std::hash<uint64_t>>(
                    hostBuf.pairs,
                    [](const PersonMsgPair &p)
                    { return encodePairKey(p.personVid, p.msgVid); });

                hostBuf.uniquePairs = CPU::Aggregate<decltype(groups), PersonMsgPair>(
                    groups,
                    [](const uint64_t &key, const std::vector<PersonMsgPair> &)
                    {
                        return PersonMsgPair{
                            static_cast<VID>(key >> 32),
                            static_cast<VID>(key & 0xffffffffu)};
                    });

                uniqueOnHost = true;
                uniqueBytes = hostBuf.uniquePairs.size() * sizeof(PersonMsgPair);
            }

            dynSched.commit(s_dedup, uniqueBytes);

            // Step 3-4: group by person and aggregate counts
            auto s_count = dynSched.decideNext();
            Backend countBackend = s_count.backend;
            bool countsOnDevice = false;

            if (hostBuf.uniquePairs.empty() && !uniqueOnDevice)
            {
                hostBuf.personResults.clear();
            }
            else if (countBackend == Backend::GPU)
            {
                if (s_count.waitBeforeExecute && s_count.waitFn)
                    s_count.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);
                if (!uniqueOnDevice)
                {
                    gpuBuf.uniquePairs.copyFromHost(hostBuf.uniquePairs, defaultStream);
                }

                auto groups = GPU::GroupBy<VID, PersonMsgPair>(
                    gpuBuf.uniquePairs,
                    GPU::makeSelector([] __device__(const PersonMsgPair &p)
                                      { return p.personVid; }),
                    defaultStream);

                gpuBuf.personResults.free(defaultStream);
                gpuBuf.personResults = GPU::Aggregate<VID, PersonMsgPair, Result>(
                    groups,
                    GpuResultAggregator{gpuStage.personIds.data},
                    defaultStream);

                countsOnDevice = gpuBuf.personResults.size() > 0;
                groups.free(defaultStream);

                gpuBuf.personResults.copyToHost(hostBuf.personResults, defaultStream);
                cudaStreamSynchronize(defaultStream);
            }
            else
            {
                if (!uniqueOnHost)
                {
                    gpuBuf.uniquePairs.copyToHost(hostBuf.uniquePairs, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                }

                auto groups = CPU::GroupBy<VID, PersonMsgPair, VIDHash>(
                    hostBuf.uniquePairs,
                    [](const PersonMsgPair &p)
                    { return p.personVid; });

                hostBuf.personResults = CPU::Aggregate<decltype(groups), Result>(
                    groups,
                    [&](const VID &personVid, const std::vector<PersonMsgPair> &group) -> Result
                    {
                        return Result{
                            person.id[personVid],
                            static_cast<uint32_t>(group.size())};
                    });
            }

            dynSched.commit(s_count, hostBuf.personResults.size() * sizeof(Result));

            // Step 5: TopK
            auto s_topk = dynSched.decideNext();
            Backend topkBackend = s_topk.backend;
            std::vector<Result> finalResults;
            uint32_t k = static_cast<uint32_t>(std::min<size_t>(LIMIT, hostBuf.personResults.size()));

            if (hostBuf.personResults.empty() && !countsOnDevice)
            {
                finalResults.clear();
            }
            else if (topkBackend == Backend::GPU && k > 0)
            {
                if (!countsOnDevice)
                {
                    gpuBuf.personResults.copyFromHost(hostBuf.personResults, defaultStream);
                }

                auto d_top = GPU::TopK(gpuBuf.personResults, k, defaultStream);
                d_top.copyToHost(finalResults, defaultStream);
                cudaStreamSynchronize(defaultStream);
                d_top.free(defaultStream);
            }
            else
            {
                finalResults = CPU::TopK(hostBuf.personResults, k);
            }

            dynSched.commit(s_topk, finalResults.size() * sizeof(Result));

            printParam(pi, param);
            printResults(finalResults);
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
} // namespace BI17
