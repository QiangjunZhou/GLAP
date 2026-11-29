#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI7
{
    using namespace BI;

    // Param - tag:STRING
    struct Param
    {
        LongString tag;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-7" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString tag = fields[0];
            params.push_back(Param{tag});
            return true;
        };
        if (!BI::readCSVFile(filename, processLine, 1))
        {
            printf("Error: failed to parse parameters\n");
            return false;
        }
#ifdef DEBUG_PRINT_PARAMS
        printf("Number of [params]: %lu\n", params.size());
#endif
        return true;
    }

    inline void printParam(uint32_t pi, const Param &param)
    {
        printf("%d-Parameter: %s\n", pi, param.tag.c_str());
    }
}

/* Main function */
namespace BI7
{
    static const int LIMIT = 100;

    struct Result
    {
        LongString relatedTagName;
        uint32_t count;

        /* operator< for sorting by
         * count ↓
         * relatedTagName ↑
         */
        bool operator<(const Result &other) const
        {
            if (count != other.count)
                return count > other.count;
            else
                return relatedTagName < other.relatedTagName;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%s,%u\n", BI::csvEscape(result.relatedTagName).c_str(), result.count);
        }
        printf("\n");
    }

    /* BI7: Related topics
     * description:
     * Find all Messages that have a given $tag.
     * Find the related Tags attached to (direct) reply Comments of these Messages,
     * but only of those reply Comments that do not have the given $tag.
     * Group the related Tags by name, and get the count of replies in each group.
     */

}

namespace BI7
{
    using namespace GLAP;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    struct TagCount
    {
        BI::VID tagVid;
        uint32_t count;
    };

    struct CommentTagEdge
    {
        BI::VID cmtVid;
        BI::VID tagVid;
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> taggedPost;
        DeviceEdgeCSR<VID> taggedCmt;
        DeviceEdgeCSR<VID> cmtTag;
        RangeNumMapCUDA postCmt;
        RangeNumMapCUDA cmtSubCmt;
        DeviceVector<CommentTagEdge> cmtTagEdges;

        GPU::StagingHandle staging;
        size_t stagedBytes = 0;
        VID commentNum = 0;
        VID tagNum = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &taggedPostHost = graph.taggedPost;
            const auto &taggedCmtHost = graph.taggedCmt;
            const auto &cmtTagHost = graph.cmtTag;
            const auto &postCmtHost = graph.postCmt;
            const auto &cmtSubCmtHost = graph.cmtSubCmt;

            commentNum = graph.commentNum;
            tagNum = graph.tagNum;

            std::vector<CommentTagEdge> hostTagEdges;
            hostTagEdges.reserve(cmtTagHost.value.size());
            for (VID c = 0; c < graph.commentNum; ++c)
            {
                auto start = cmtTagHost.offset[c];
                auto end = cmtTagHost.offset[c + 1];
                for (VID i = start; i < end; ++i)
                {
                    hostTagEdges.push_back(CommentTagEdge{c, cmtTagHost.value[i]});
                }
            }

            stagedBytes =
                taggedPostHost.offset.size() * sizeof(uint32_t) + taggedPostHost.value.size() * sizeof(VID) +
                taggedCmtHost.offset.size() * sizeof(uint32_t) + taggedCmtHost.value.size() * sizeof(VID) +
                cmtTagHost.offset.size() * sizeof(uint32_t) + cmtTagHost.value.size() * sizeof(VID) +
                (postCmtHost.offset.size() + postCmtHost.num.size() + graph.postNum) * sizeof(VID) +
                (cmtSubCmtHost.offset.size() + cmtSubCmtHost.num.size() + graph.commentNum) * sizeof(VID) +
                hostTagEdges.size() * sizeof(CommentTagEdge);

            staging.begin(stageStream, stagedBytes);

            taggedPost.copyFromHost(taggedPostHost.offset, taggedPostHost.value, stageStream);
            taggedCmt.copyFromHost(taggedCmtHost.offset, taggedCmtHost.value, stageStream);
            cmtTag.copyFromHost(cmtTagHost.offset, cmtTagHost.value, stageStream);

            postCmt.copyFromHost(postCmtHost, graph.postNum, stageStream);
            cmtSubCmt.copyFromHost(cmtSubCmtHost, graph.commentNum, stageStream);

            cmtTagEdges.copyFromHost(hostTagEdges, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            taggedPost.free(stream);
            taggedCmt.free(stream);
            cmtTag.free(stream);
            postCmt.free(stream);
            cmtSubCmt.free(stream);
            cmtTagEdges.free(stream);
            staging.release(stream);
            stagedBytes = 0;
            commentNum = 0;
            tagNum = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<uint8_t> replyMask;
        DeviceVector<uint8_t> hasTargetTag;
        DeviceVector<CommentTagEdge> filteredEdges;
        DeviceVector<TagCount> tagCounts;

        void release(cudaStream_t stream = 0)
        {
            replyMask.free(stream);
            hasTargetTag.free(stream);
            filteredEdges.free(stream);
            tagCounts.free(stream);
        }
    };

    // Helper: build list of reply comments for a set of source messages
    template <typename RangeNumMapT>
    static inline void appendRepliesFromSources(
        const std::vector<BI::VID> &srcMsgs,
        RangeNumMapT &srcToReply, // postCmt or cmtSubCmt
        std::vector<BI::VID> &outReplyCmts,
        uint32_t is_cmt_off = 0)
    {
        using namespace GLAP::CPU;
        outReplyCmts.reserve(outReplyCmts.size() + srcMsgs.size() * 2u);
        BI::VID idx;
        for (auto src : srcMsgs)
        {
            if (srcToReply.getMapValue(src, idx))
            {
                BI::VID cmt_start = srcToReply.offset[idx + is_cmt_off];
                BI::VID cmt_end = cmt_start + srcToReply.num[idx];
                for (BI::VID c = cmt_start; c < cmt_end; ++c)
                    outReplyCmts.push_back(c);
            }
        }
    }

    // Helper: predicate "comment has given tag?"
    static inline bool commentHasTag(const BI::EdgePack &cmtTag, BI::VID cmt, BI::VID tag_vid)
    {
        auto r = GLAP::CPU::GetRangeFromIndex(cmtTag, cmt);

        for (BI::VID i = r.first; i < r.second; ++i)
        {
            if (cmtTag.value[i] == tag_vid)
                return true;
        }
        return false;
    }

    static inline void computeTagCountsCPU_op(Graph &graph, VID tagVid,
                                              std::vector<VID> &postsWithTag,
                                              std::vector<VID> &cmtsWithTag,
                                              std::vector<VID> &replyFromPosts,
                                              std::vector<VID> &replyFromCmts,
                                              std::vector<VID> &allReplyCmts,
                                              std::vector<CommentTagEdge> &cmtTagEdges,
                                              std::vector<CommentTagEdge> &filteredEdges,
                                              std::vector<TagCount> &tagCounts)
    {
        auto &taggedPost = graph.taggedPost;
        auto &taggedCmt = graph.taggedCmt;
        auto &postCmt = graph.postCmt;
        auto &cmtSubCmt = graph.cmtSubCmt;
        auto &cmtTag = graph.cmtTag;
        const VID postNum = graph.postNum;
        const VID cmtNum = graph.commentNum;

        postsWithTag = CPU::TraversalEdges(
            taggedPost, tagVid, tagVid + 1,
            [](BI::VID)
            { return true; },
            [](BI::VID)
            { return true; },
            [](BI::VID, BI::VID post)
            { return post; },
            postNum);

        cmtsWithTag = CPU::TraversalEdges(
            taggedCmt, tagVid, tagVid + 1,
            [](BI::VID)
            { return true; },
            [](BI::VID)
            { return true; },
            [](BI::VID, BI::VID cmt)
            { return cmt; },
            cmtNum);

        replyFromPosts.clear();
        replyFromCmts.clear();
        appendRepliesFromSources(postsWithTag, postCmt, replyFromPosts, 0);
        appendRepliesFromSources(cmtsWithTag, cmtSubCmt, replyFromCmts, 1);

        allReplyCmts.clear();
        allReplyCmts.reserve(replyFromPosts.size() + replyFromCmts.size());
        allReplyCmts.insert(allReplyCmts.end(), replyFromPosts.begin(), replyFromPosts.end());
        allReplyCmts.insert(allReplyCmts.end(), replyFromCmts.begin(), replyFromCmts.end());

        auto filteredReplyCmts = CPU::Filter<VID>(
            allReplyCmts,
            [&](const BI::VID &cmt)
            { return !commentHasTag(cmtTag, cmt, tagVid); });

        // Build valid reply mask
        std::vector<uint8_t> validReply(cmtNum, 0);
        for (auto c : filteredReplyCmts)
            validReply[c] = 1;

        // Mark comments that already have target tag
        std::vector<uint8_t> hasTargetTag(cmtNum, 0);

        // Materialize comment->tag edges (host, reusable buffer)
        cmtTagEdges.clear();
        cmtTagEdges.reserve(cmtTag.value.size());
        for (VID c = 0; c < cmtNum; ++c)
        {
            auto r = CPU::GetRangeFromIndex(cmtTag, c);
            for (VID i = r.first; i < r.second; ++i)
            {
                auto t = cmtTag.value[i];
                if (t == tagVid)
                    hasTargetTag[c] = 1;
                cmtTagEdges.push_back(CommentTagEdge{c, t});
            }
        }

        filteredEdges = CPU::Filter<CommentTagEdge>(
            cmtTagEdges,
            [&](const CommentTagEdge &e)
            { return validReply[e.cmtVid] && !hasTargetTag[e.cmtVid] && e.tagVid != tagVid; });

        if (filteredEdges.empty())
        {
            tagCounts.clear();
            return;
        }

        auto groups = CPU::GroupBy<VID, CommentTagEdge, std::hash<VID>>(
            filteredEdges,
            [](const CommentTagEdge &e)
            { return e.tagVid; });

        tagCounts = CPU::Aggregate<decltype(groups), TagCount>(
            groups,
            [](const VID &key, const std::vector<CommentTagEdge> &bucket) -> TagCount
            {
                return TagCount{key, static_cast<uint32_t>(bucket.size())};
            });
    }

    static inline void computeTagCountsGPU_op(const GPUPipelineContext &ctx,
                                              VID tagVid,
                                              GPUReusableBuffers &buf,
                                              std::vector<TagCount> &tagCounts,
                                              StreamExecutor &streams)
    {
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto postHandle = streams.next();
        auto cmtHandle = streams.next();
        auto postStream = postHandle.stream;
        auto cmtStream = cmtHandle.stream;

        // ensure kernel streams wait for data allocation/copy
        streams.wait_on(postHandle, ctx.staging.readyEvent);
        streams.wait_on(cmtHandle, ctx.staging.readyEvent);

        const auto cmtNum = ctx.commentNum;

        buf.replyMask.resize(cmtNum, defaultStream);
        buf.hasTargetTag.resize(cmtNum, defaultStream);
        cudaMemsetAsync(buf.replyMask.data, 0, cmtNum * sizeof(uint8_t), defaultStream);

        auto initReady = streams.record_event(defaultHandle);
        streams.wait_on(postHandle, initReady);
        streams.wait_on(cmtHandle, initReady);

        auto postProcess = [mask = buf.replyMask.data,
                            idx = ctx.postCmt.idx_plus_one,
                            off = ctx.postCmt.offset,
                            num = ctx.postCmt.num] __device__(uint32_t, VID postVid)
        {
            uint32_t mIdx = idx[postVid];
            VID start = off[mIdx];
            VID count = num[mIdx];
            for (VID i = 0; i < count; ++i)
            {
                mask[start + i] = 1;
            }
        };

        auto cmtProcess = [mask = buf.replyMask.data,
                           idx = ctx.cmtSubCmt.idx_plus_one,
                           off = ctx.cmtSubCmt.offset,
                           num = ctx.cmtSubCmt.num] __device__(uint32_t, VID cmtVid)
        {
            uint32_t mIdx = idx[cmtVid];
            VID start = off[mIdx + 1];
            VID count = num[mIdx];
            for (VID i = 0; i < count; ++i)
            {
                mask[start + i] = 1;
            }
        };

        GPU::TraversalEdges<VID>(
            ctx.taggedPost,
            tagVid,
            1,
            0,
            ctx.taggedPost.dst.size(),
            GPU::NullFilter{},
            GPU::NullFilter{},
            postProcess,
            postStream);

        GPU::TraversalEdges<VID>(
            ctx.taggedCmt,
            tagVid,
            1,
            0,
            ctx.taggedCmt.dst.size(),
            GPU::NullFilter{},
            GPU::NullFilter{},
            cmtProcess,
            cmtStream);

        GPU::Projection<uint8_t>(
            cmtNum,
            [toff = ctx.cmtTag.offsets.data,
             tdst = ctx.cmtTag.dst.data,
             tagVid] __device__(uint32_t cmt) -> uint8_t
            {
                uint32_t start = toff[cmt];
                uint32_t end = toff[cmt + 1];
                for (uint32_t i = start; i < end; ++i)
                {
                    if (tdst[i] == tagVid)
                        return 1;
                }
                return 0;
            },
            buf.hasTargetTag,
            defaultStream);

        auto postReady = streams.record_event(postHandle);
        auto cmtReady = streams.record_event(cmtHandle);
        streams.wait_on(defaultHandle, postReady);
        streams.wait_on(defaultHandle, cmtReady);

        auto edgePred = [mask = buf.replyMask.data,
                         has = buf.hasTargetTag.data,
                         tagVid] __device__(const CommentTagEdge &e)
        {
            return mask[e.cmtVid] && !has[e.cmtVid] && e.tagVid != tagVid;
        };

        GPU::Filter(ctx.cmtTagEdges, edgePred, buf.filteredEdges, defaultStream);
        cudaStreamSynchronize(defaultStream);

        if (buf.filteredEdges.size() == 0)
        {
            tagCounts.clear();
            return;
        }

        auto keySelector = [] __device__(const CommentTagEdge &e) -> VID
        { return e.tagVid; };

        auto groups = GPU::GroupBy<VID, CommentTagEdge>(buf.filteredEdges, keySelector, defaultStream);

        auto agg = GPU::makeAggregator(
            [] __device__(VID key, const CommentTagEdge *, uint32_t n)
            { return TagCount{key, n}; });

        buf.tagCounts.free(defaultStream);
        buf.tagCounts = GPU::Aggregate<VID, CommentTagEdge, TagCount>(groups, agg, defaultStream);

        buf.tagCounts.copyToHost(tagCounts, defaultStream);
        cudaStreamSynchronize(defaultStream);

        groups.free(defaultStream);
    }

    static inline std::vector<Result> finalizeCPU_op(const Graph &graph, const std::vector<TagCount> &tagCounts)
    {
        if (tagCounts.empty())
            return {};

        auto projected = CPU::Projection<Result>(
            static_cast<uint32_t>(tagCounts.size()),
            [&](uint32_t i) -> Result
            {
                const auto &tc = tagCounts[i];
                return Result{graph.tag.name.getStr(tc.tagVid), tc.count};
            });

        return CPU::TopK(projected, LIMIT);
    }

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        std::vector<VID> postsWithTag;
        std::vector<VID> cmtsWithTag;
        std::vector<VID> replyFromPosts;
        std::vector<VID> replyFromCmts;
        std::vector<VID> allReplyCmts;
        std::vector<CommentTagEdge> cmtTagEdges;
        std::vector<CommentTagEdge> filteredEdges;
        std::vector<TagCount> tagCounts;
    };

    inline void initRuntime(const Config &cfg, BI::Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        const VID tagNum = graph.tagNum;
        if (cfg.pool_optimization)
        {
            const size_t max_related = static_cast<size_t>(graph.cmtTag.value.size());
            const size_t max_tags = static_cast<size_t>(tagNum);
            size_t coarse_in = max_related * (sizeof(BI::VID) + sizeof(uint32_t));
            size_t coarse_peak = coarse_in + max_tags * (sizeof(uint32_t) + sizeof(TagCount));
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(coarse_peak, coarse_in);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        runtime.gpuStage.launch(graph, stageStream);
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

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        using namespace GLAP;
        using namespace GLAP::CPU;
        using namespace GLAP::GPU;
        using namespace GLAP::Hybrid;
        using namespace BI;

        auto &tagMap = graph.tagMap;
        const VID tagNum = graph.tagNum;

        auto &streams = *runtime.streams;
        auto defaultStream = streams.get_default_stream();

        double comp_time_start = timestamp();
        double mem_time = 0.0;
        auto &postsWithTag = runtime.postsWithTag;
        auto &cmtsWithTag = runtime.cmtsWithTag;
        auto &replyFromPosts = runtime.replyFromPosts;
        auto &replyFromCmts = runtime.replyFromCmts;
        auto &allReplyCmts = runtime.allReplyCmts;
        auto &cmtTagEdges = runtime.cmtTagEdges;
        auto &filteredEdges = runtime.filteredEdges;
        auto &tagCounts = runtime.tagCounts;
        auto &gpuBuf = runtime.gpuBuf;
        auto &gpuStage = runtime.gpuStage;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const auto tag_vid = tagMap.at(param.tag);

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::Projection,
                OperationType::Filter,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::Projection,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            attachStagingProbe(infos[0], gpuStage.staging, gpuStage.stagedBytes,
                               static_cast<double>(cfg.copy_speed), defaultStream);
            infos[5] = infos[0];
            const size_t tagged_post_edges =
                static_cast<size_t>(graph.taggedPost.offset[tag_vid + 1] - graph.taggedPost.offset[tag_vid]);
            const size_t tagged_cmt_edges =
                static_cast<size_t>(graph.taggedCmt.offset[tag_vid + 1] - graph.taggedCmt.offset[tag_vid]);
            const size_t traversal_edges = tagged_post_edges > tagged_cmt_edges ? tagged_post_edges : tagged_cmt_edges;
            infos[0].src = 1;
            infos[0].edges = traversal_edges;
            infos[0].atomic_process = false;

            PipelineSpec frontPart{{0, 1, 2, 3, 4}, static_cast<size_t>(graph.cmtTag.value.size()) * sizeof(VID), DataComplexity::Simple};
            PipelineSpec tailPart{{5, 6}, static_cast<size_t>(tagNum) * sizeof(Result), DataComplexity::Complex};

            DynamicScheduler dynSched(scheduler, plan, infos, {frontPart, tailPart});

            auto s_front = dynSched.decideNext();

            if (s_front.backend == Backend::GPU)
            {
                if (s_front.waitBeforeExecute && s_front.waitFn)
                    s_front.waitFn();

                computeTagCountsGPU_op(gpuStage, tag_vid, gpuBuf, tagCounts, streams);
            }
            else
            {
                computeTagCountsCPU_op(graph, tag_vid,
                                       postsWithTag, cmtsWithTag,
                                       replyFromPosts, replyFromCmts,
                                       allReplyCmts,
                                       cmtTagEdges, filteredEdges,
                                       tagCounts);
            }

            dynSched.commit(s_front, tagCounts.size() * sizeof(TagCount));

            auto s_tail = dynSched.decideNext();

            // Finalization runs on CPU for string handling
            std::vector<Result> topResults = finalizeCPU_op(graph, tagCounts);

            dynSched.commit(s_tail, topResults.size() * sizeof(Result));

            printParam(pi, param);
            printResults(topResults);
        }

        double comp_time_end = timestamp();
        return (comp_time_end - comp_time_start) - mem_time;
    }

    inline double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        Runtime runtime;
        initRuntime(cfg, graph, runtime);
        double elapsed = hybrid_exec(cfg, scheduler, graph, params, runtime);
        releaseRuntime(runtime);
        return elapsed;
    }
} // namespace BI7
