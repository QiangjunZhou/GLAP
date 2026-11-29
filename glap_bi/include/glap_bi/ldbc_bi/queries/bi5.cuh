#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI5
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
        std::string csv_name = "bi-5" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString tag = fields[0];
            params.emplace_back(Param{tag});
            return true;
        };
        if (!BI::readCSVFile(filename, processLine, 1))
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
        printf("%d-Parameter: %s\n", pi, param.tag.c_str());
    }
}

/* Main function */
namespace BI5
{
    static const int LIMIT = 100;

    struct Result
    {
        ID personId;
        uint32_t replyCount;
        uint32_t likeCount;
        uint32_t messageCount;
        uint32_t score;

        /* operator< for sorting by
         * score ↓
         * person.id ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (score != other.score)
                return score > other.score;
            else
                return personId < other.personId;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu,%u,%u,%u,%u\n", result.personId,
                   result.replyCount, result.likeCount, result.messageCount, result.score);
        }
        printf("\n");
    }

    /* BI5: Most active posters of a given topic
     * description:
     * Get each Person (person) who has created a Message (message) with a given $tag (direct relation, not transitive).
     * Considering only these Messages, for each Person node:
     * • Count its Messages (messageCount).
     * • Count likes (likeCount) to its Messages.
     * • Count Comments (replyCount) in reply to its Messages.
     *
     * The score is calculated according to the following formula: 1 × messageCount + 2 × replyCount + 10 × likeCount.
     */

}

namespace BI5
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // Aggregated per person
    struct PersonAgg
    {
        BI::VID personVid;
        uint32_t msgCount;
        uint32_t likeCount;
        uint32_t replyCount;
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> personPost;
        DeviceEdgeCSR<VID> personCmt;

        DeviceEdgeCSR<VID> postTag;
        DeviceEdgeCSR<VID> cmtTag;

        DeviceVector<uint32_t> postLikerOff;
        DeviceVector<uint32_t> cmtLikerOff;

        RangeNumMapCUDA postCmt;
        RangeNumMapCUDA cmtSubCmt;

        DeviceVector<ID> personIds;

        GPU::StagingHandle staging;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &personPostHost = graph.personPost;
            const auto &personCmtHost = graph.personCmt;

            const auto &postTagHost = graph.postTag;
            const auto &cmtTagHost = graph.cmtTag;

            const auto &postLikersHost = graph.postLikers;
            const auto &cmtLikersHost = graph.cmtLikers;

            const auto &postCmtHost = graph.postCmt;
            const auto &cmtSubCmtHost = graph.cmtSubCmt;

            const auto &personHost = graph.person;

            size_t stagedBytes =
                personPostHost.offset.size() * sizeof(uint32_t) + personPostHost.value.size() * sizeof(VID) +
                personCmtHost.offset.size() * sizeof(uint32_t) + personCmtHost.value.size() * sizeof(VID) +
                postTagHost.offset.size() * sizeof(uint32_t) + postTagHost.value.size() * sizeof(VID) +
                cmtTagHost.offset.size() * sizeof(uint32_t) + cmtTagHost.value.size() * sizeof(VID) +
                postLikersHost.offset.size() * sizeof(uint32_t) +
                cmtLikersHost.offset.size() * sizeof(uint32_t) +
                (postCmtHost.offset.size() + postCmtHost.num.size() + graph.postNum) * sizeof(VID) +
                (cmtSubCmtHost.offset.size() + cmtSubCmtHost.num.size() + graph.commentNum) * sizeof(VID) +
                personHost.id.size() * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            personCmt.copyFromHost(personCmtHost.offset, personCmtHost.value, stageStream);

            postTag.copyFromHost(postTagHost.offset, postTagHost.value, stageStream);
            cmtTag.copyFromHost(cmtTagHost.offset, cmtTagHost.value, stageStream);

            postLikerOff.copyFromHost(postLikersHost.offset, stageStream);
            cmtLikerOff.copyFromHost(cmtLikersHost.offset, stageStream);

            postCmt.copyFromHost(postCmtHost, graph.postNum, stageStream);
            cmtSubCmt.copyFromHost(cmtSubCmtHost, graph.commentNum, stageStream);

            personIds.copyFromHost(personHost.id, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            personPost.free(stream);
            personCmt.free(stream);

            postTag.free(stream);
            cmtTag.free(stream);

            postLikerOff.free(stream);
            cmtLikerOff.free(stream);

            postCmt.free(stream);
            cmtSubCmt.free(stream);

            personIds.free(stream);

            staging.release(stream);
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<PersonAgg> aggs;
        DeviceVector<PersonAgg> filteredAggs;
        DeviceVector<Result> projected;
        DeviceVector<Result> nonZero;
        DeviceVector<Result> top;

        void release(cudaStream_t stream = 0)
        {
            aggs.free(stream);
            filteredAggs.free(stream);
            projected.free(stream);
            nonZero.free(stream);
            top.free(stream);
        }
    };

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        std::vector<PersonAgg> personAggs;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto &asyncMemPool = GPU::AsyncMemPool::Instance();
        auto &hostMemPool = GPU::HostMemPool::Instance();
        const VID personNum = graph.personNum;

        if (cfg.pool_optimization)
        {
            const size_t coarse_in = personNum * (sizeof(PersonAgg) + sizeof(Result));
            const size_t coarse_peak = coarse_in * 2;
            asyncMemPool.autoTunePoolThreshold(coarse_peak, coarse_in);
            hostMemPool.useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        runtime.gpuStage.launch(graph, stageStream);
        runtime.personAggs.reserve(personNum);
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

    inline bool hasDirectTagCPU(const BI::EdgePack &msgTag, BI::VID msgVid, BI::VID tagVid)
    {
        auto start = msgTag.offset[msgVid];
        auto end = msgTag.offset[msgVid + 1];
        for (auto i = start; i < end; ++i)
        {
            if (msgTag.value[i] == tagVid)
                return true;
        }
        return false;
    }

    inline uint32_t replyCountCPU(const BI::RangeNumMap &msgCmt, BI::VID msgVid)
    {
        uint32_t cmtCount = 0;
        BI::VID idx = 0;
        if (getHashMapValue(msgCmt.map, msgVid, idx))
            cmtCount = msgCmt.num[idx];
        return cmtCount;
    }

    inline uint32_t likeCountCPU(const BI::EdgePack &msgLikers, BI::VID msgVid)
    {
        return static_cast<uint32_t>(msgLikers.offset[msgVid + 1] - msgLikers.offset[msgVid]);
    }

    static inline void
    computePersonAggCPU_op(const Graph &graph, VID tagVid, VID personNum,
                           std::vector<PersonAgg> &personAggs)
    {
        const auto &personPost = graph.personPost;
        const auto &personCmt = graph.personCmt;
        const auto &postTag = graph.postTag;
        const auto &cmtTag = graph.cmtTag;
        const auto &postCmt = graph.postCmt;
        const auto &cmtSubCmt = graph.cmtSubCmt;

        auto selector = [&](uint32_t person_vid) -> PersonAgg
        {
            uint32_t msg = 0, like = 0, reply = 0;

            // Posts
            {
                auto start = personPost.offset[person_vid];
                auto end = personPost.offset[person_vid + 1];
                for (auto i = start; i < end; ++i)
                {
                    VID postVid = personPost.value[i];
                    if (!hasDirectTagCPU(postTag, postVid, tagVid))
                        continue;
                    msg += 1;
                    like += likeCountCPU(graph.postLikers, postVid);
                    reply += replyCountCPU(postCmt, postVid);
                }
            }

            // Comments
            {
                auto start = personCmt.offset[person_vid];
                auto end = personCmt.offset[person_vid + 1];
                for (auto i = start; i < end; ++i)
                {
                    VID cmtVid = personCmt.value[i];
                    if (!hasDirectTagCPU(cmtTag, cmtVid, tagVid))
                        continue;
                    msg += 1;
                    like += likeCountCPU(graph.cmtLikers, cmtVid);
                    reply += replyCountCPU(cmtSubCmt, cmtVid);
                }
            }

            return PersonAgg{static_cast<VID>(person_vid), msg, like, reply};
        };

        auto projected = CPU::Projection<PersonAgg>(personNum, selector);

        personAggs = CPU::Filter<PersonAgg>(
            projected,
            [](const PersonAgg &a)
            {
                uint32_t score = a.msgCount + 2 * a.replyCount + 10 * a.likeCount;
                return score > 0;
            });
    }

    static inline uint32_t
    computePersonAggGPU_op(const GPUPipelineContext &ctx, VID tagVid, VID personNum,
                           DeviceVector<PersonAgg> &dAggs,
                           DeviceVector<PersonAgg> &dFiltered,
                           cudaStream_t stream)
    {
        auto hasPostTag = [toff = ctx.postTag.offsets.data,
                           tdst = ctx.postTag.dst.data,
                           tagVid] __device__(VID msgVid) -> bool
        {
            uint32_t start = toff[msgVid];
            uint32_t end = toff[msgVid + 1];
            for (uint32_t i = start; i < end; ++i)
            {
                if (tdst[i] == tagVid)
                    return true;
            }
            return false;
        };

        auto hasCmtTag = [toff = ctx.cmtTag.offsets.data,
                          tdst = ctx.cmtTag.dst.data,
                          tagVid] __device__(VID msgVid) -> bool
        {
            uint32_t start = toff[msgVid];
            uint32_t end = toff[msgVid + 1];
            for (uint32_t i = start; i < end; ++i)
            {
                if (tdst[i] == tagVid)
                    return true;
            }
            return false;
        };

        auto selector = [=] __device__(uint32_t person_vid) -> PersonAgg
        {
            uint32_t msg = 0, like = 0, reply = 0;

            // Posts
            {
                uint32_t start = ctx.personPost.offsets[person_vid];
                uint32_t end = ctx.personPost.offsets[person_vid + 1];
                for (uint32_t i = start; i < end; ++i)
                {
                    VID postVid = ctx.personPost.dst[i];
                    if (hasPostTag(postVid))
                    {
                        msg += 1;
                        like += (ctx.postLikerOff[postVid + 1] - ctx.postLikerOff[postVid]);
                        auto idx = ctx.postCmt.idx_plus_one[postVid];
                        reply += ctx.postCmt.num[idx];
                    }
                }
            }

            // Comments
            {
                uint32_t start = ctx.personCmt.offsets[person_vid];
                uint32_t end = ctx.personCmt.offsets[person_vid + 1];
                for (uint32_t i = start; i < end; ++i)
                {
                    VID cmtVid = ctx.personCmt.dst[i];
                    if (hasCmtTag(cmtVid))
                    {
                        msg += 1;
                        like += (ctx.cmtLikerOff[cmtVid + 1] - ctx.cmtLikerOff[cmtVid]);
                        auto idx = ctx.cmtSubCmt.idx_plus_one[cmtVid];
                        reply += ctx.cmtSubCmt.num[idx];
                    }
                }
            }

            return PersonAgg{static_cast<VID>(person_vid), msg, like, reply};
        };

        GPU::Projection<PersonAgg>(personNum, selector, dAggs, stream);

        auto pred = [] __device__(const PersonAgg &a)
        {
            uint32_t score = a.msgCount + 2 * a.replyCount + 10 * a.likeCount;
            return score > 0;
        };

        GPU::Filter(dAggs, pred, dFiltered, stream);
        cudaStreamSynchronize(stream);

        return dFiltered.size();
    }

    static inline std::vector<Result>
    finalPipelineCPU_op(const Graph &graph, const std::vector<PersonAgg> &personAggs)
    {
        const auto &person = graph.person;

        auto projected = CPU::Projection<Result>(
            static_cast<uint32_t>(personAggs.size()),
            [&](uint32_t i) -> Result
            {
                const auto &a = personAggs[i];
                ID personId = person.id[a.personVid];
                uint32_t score = 1u * a.msgCount + 2u * a.replyCount + 10u * a.likeCount;
                return Result{personId, a.replyCount, a.likeCount, a.msgCount, score};
            });

        auto filtered = CPU::Filter<Result>(
            projected,
            [](const Result &r)
            { return r.score > 0; });

        return CPU::TopK<Result>(filtered, LIMIT);
    }

    static inline std::vector<Result>
    finalPipelineGPU_op(const GPUPipelineContext &ctx,
                        DeviceVector<PersonAgg> &dAggs,
                        DeviceVector<Result> &dProjected,
                        DeviceVector<Result> &dNonZero,
                        DeviceVector<Result> &dTop,
                        const std::vector<PersonAgg> *personAggs,
                        cudaStream_t stream)
    {
        if (personAggs)
        {
            dAggs.copyFromHost(*personAggs, stream);
            cudaStreamSynchronize(stream);
        }

        uint32_t aggCount = dAggs.size();
        if (aggCount == 0)
            return {};

        auto projSelector = [ids = ctx.personIds.data,
                             aggs = dAggs.data] __device__(uint32_t i) -> Result
        {
            const auto &a = aggs[i];
            ID pid = ids[a.personVid];
            uint32_t score = 1u * a.msgCount + 2u * a.replyCount + 10u * a.likeCount;
            return Result{pid, a.replyCount, a.likeCount, a.msgCount, score};
        };

        GPU::Projection<Result>(aggCount, projSelector, dProjected, stream);

        auto scorePred = [] __device__(const Result &r) -> bool
        {
            return r.score > 0;
        };

        GPU::Filter(dProjected, scorePred, dNonZero, stream);
        cudaStreamSynchronize(stream);

        uint32_t nz = dNonZero.size();
        if (nz == 0)
            return {};

        uint32_t k = std::min<uint32_t>(LIMIT, nz);

        // Reuse top buffer by releasing previous allocation if needed
        dTop.free(stream);
        dTop = GPU::TopK<Result>(dNonZero, k, stream);

        std::vector<Result> results;
        dTop.copyToHost(results, stream);
        cudaStreamSynchronize(stream);

        return results;
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        using namespace GLAP;
        using namespace GLAP::CPU;
        using namespace GLAP::GPU;
        using namespace GLAP::Hybrid;
        using namespace BI;

        auto &tagMap = graph.tagMap;

        const VID personNum = graph.personNum;
        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = streams.get_default_stream();

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        auto &personAggs = runtime.personAggs;
        auto &gpuBuf = runtime.gpuBuf;
        auto &gpuStage = runtime.gpuStage;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            auto &param = params[pi];
            VID tag_vid = tagMap.at(param.tag);

            std::vector<OperationType> plan = {
                OperationType::Projection,
                OperationType::Filter,
                OperationType::Projection,
                OperationType::Filter,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());

            attachStagingProbe(infos[0], gpuStage.staging, personNum * sizeof(PersonAgg),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec statsPart{{0, 1}, personNum * sizeof(PersonAgg), DataComplexity::Simple};

            attachStagingProbe(infos[2], gpuStage.staging, personNum * sizeof(Result),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec tailPart{{2, 3, 4}, personNum * sizeof(Result), DataComplexity::Simple};

            DynamicScheduler dynSched(scheduler, plan, infos, {statsPart, tailPart});

            // Stage A: per-person stats
            auto s_stats = dynSched.decideNext();

            personAggs.clear();
            uint32_t filteredAggCount = 0;

            if (s_stats.backend == Backend::GPU)
            {
                if (s_stats.waitBeforeExecute && s_stats.waitFn)
                    s_stats.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);
                filteredAggCount = computePersonAggGPU_op(gpuStage, tag_vid, personNum,
                                                          gpuBuf.aggs, gpuBuf.filteredAggs,
                                                          defaultStream);
            }
            else
            {
                computePersonAggCPU_op(graph, tag_vid, personNum, personAggs);
            }

            size_t producedAggBytes = (s_stats.backend == Backend::GPU)
                                          ? static_cast<size_t>(filteredAggCount) * sizeof(PersonAgg)
                                          : personAggs.size() * sizeof(PersonAgg);
            dynSched.commit(s_stats, producedAggBytes);

            // Stage B: finalize Results
            auto s_tail = dynSched.decideNext();

            std::vector<Result> results;

            if (s_stats.backend == Backend::GPU && s_tail.backend == Backend::CPU)
            {
                gpuBuf.filteredAggs.copyToHost(personAggs, defaultStream);
                cudaStreamSynchronize(defaultStream);
            }

            if (s_tail.backend == Backend::GPU)
            {
                if (s_tail.waitBeforeExecute && s_tail.waitFn)
                    s_tail.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);
                results = finalPipelineGPU_op(gpuStage,
                                              gpuBuf.filteredAggs,
                                              gpuBuf.projected,
                                              gpuBuf.nonZero,
                                              gpuBuf.top,
                                              s_stats.backend == Backend::CPU ? &personAggs : nullptr,
                                              defaultStream);
            }
            else
            {
                results = finalPipelineCPU_op(graph, personAggs);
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

} // namespace BI5
