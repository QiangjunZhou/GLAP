#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI8
{
    using namespace BI;

    // Param - tag:STRING|startDate:DATE|endDate:DATE
    struct Param
    {
        LongString tag;
        Date startDate;
        Date endDate;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-8" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString tag = fields[0];
            Date startDate = parseDate(fields[1]);
            Date endDate = parseDate(fields[2]);
            params.emplace_back(Param{tag, startDate, endDate});
            return true;
        };
        if (!BI::readCSVFile(filename, processLine, 3))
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
        printf("%d-Parameter: %s %s %s\n", pi, param.tag.c_str(), formatDate(param.startDate).c_str(), formatDate(param.endDate).c_str());
    }
}

/* Main function */
namespace BI8
{
    static const int LIMIT = 100;

    struct Result
    {
        ID personId;
        uint32_t score;
        uint32_t friendsScore;

        /* operator< for sorting by
         * score + friendsScore ↓
         * person.id ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            auto total = score + friendsScore;
            auto otherTotal = other.score + other.friendsScore;
            if (total != otherTotal)
                return total > otherTotal;
            else
                return personId < other.personId;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%ld,%u,%u\n", result.personId, result.score, result.friendsScore);
        }
        printf("\n");
    }

    /* BI8: Central person for a tag
     * description:
     * Given a $tag, find all Persons that are interested in the $tag
     * and/or have written a Message (Post or Comment) with a creationDate
     * after a given $startDate and that has a given $tag.
     * For each Person, compute the score as the sum of the following two aspects:
     * • 100, if the Person has this $tag as their interest, or 0 otherwise
     * • number of Messages by this Person with the given $tag
     * Also, for each Person, compute the sum of the score of the Person’s friends (friendsScore).
     */

}

namespace BI8
{
    using namespace GLAP;
    using namespace GLAP::Hybrid;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace BI;

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> personPost;
        DeviceEdgeCSR<VID> personCmt;
        DeviceEdgeCSR<VID> postTag;
        DeviceEdgeCSR<VID> cmtTag;
        DeviceEdgeCSR<VID> knowsLg;
        DeviceEdgeCSR<VID> knowsSm;
        DeviceEdgeCSR<VID> interestBy;

        DeviceVector<Date> postDate;
        DeviceVector<Date> cmtDate;
        DeviceVector<ID> personIds;

        // 0..personNum-1
        DeviceVector<uint32_t> dPersons;

        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, uint32_t personNum, cudaStream_t stageStream)
        {
            const auto &personPostHost = graph.personPost;
            const auto &personCmtHost = graph.personCmt;
            const auto &postTagHost = graph.postTag;
            const auto &cmtTagHost = graph.cmtTag;
            const auto &knowsLgHost = graph.knowsLg;
            const auto &knowsSmHost = graph.knowsSm;
            const auto &interestHost = graph.interestBy;

            const auto &postHost = graph.post;
            const auto &commentHost = graph.comment;
            const auto &personHost = graph.person;

            stagedBytes =
                personPostHost.offset.size() * sizeof(uint32_t) + personPostHost.value.size() * sizeof(VID) +
                personCmtHost.offset.size() * sizeof(uint32_t) + personCmtHost.value.size() * sizeof(VID) +
                postTagHost.offset.size() * sizeof(uint32_t) + postTagHost.value.size() * sizeof(VID) +
                cmtTagHost.offset.size() * sizeof(uint32_t) + cmtTagHost.value.size() * sizeof(VID) +
                knowsLgHost.offset.size() * sizeof(uint32_t) + knowsLgHost.value.size() * sizeof(VID) +
                knowsSmHost.offset.size() * sizeof(uint32_t) + knowsSmHost.value.size() * sizeof(VID) +
                interestHost.offset.size() * sizeof(uint32_t) + interestHost.value.size() * sizeof(VID) +
                postHost.creationDate.size() * sizeof(Date) +
                commentHost.creationDate.size() * sizeof(Date) +
                personHost.id.size() * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            personCmt.copyFromHost(personCmtHost.offset, personCmtHost.value, stageStream);
            postTag.copyFromHost(postTagHost.offset, postTagHost.value, stageStream);
            cmtTag.copyFromHost(cmtTagHost.offset, cmtTagHost.value, stageStream);

            knowsLg.copyFromHost(knowsLgHost.offset, knowsLgHost.value, stageStream);
            knowsSm.copyFromHost(knowsSmHost.offset, knowsSmHost.value, stageStream);

            interestBy.copyFromHost(interestHost.offset, interestHost.value, stageStream);

            postDate.copyFromHost(postHost.creationDate, stageStream);
            cmtDate.copyFromHost(commentHost.creationDate, stageStream);

            personIds.copyFromHost(personHost.id, stageStream);

            // Build person index list via Projection
            GPU::Projection<uint32_t>(
                personNum,
                GPU::makeSelector([] __device__(uint32_t i)
                                  { return i; }),
                dPersons, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            personPost.free(stream);
            personCmt.free(stream);
            postTag.free(stream);
            cmtTag.free(stream);
            knowsLg.free(stream);
            knowsSm.free(stream);
            interestBy.free(stream);

            postDate.free(stream);
            cmtDate.free(stream);
            personIds.free(stream);
            dPersons.free(stream);

            staging.release(stream);
        }
    };

    // CPU Operations blocks
    static inline std::vector<uint32_t>
    countTaggedMsgsCPU_op(const EdgePack &personMsg, const EdgePack &msgTag, const std::vector<Date> &msgCreation,
                          VID tagVid, Date startDate, Date endDate, uint32_t personNum)
    {
        auto alwaysSrc = [](uint32_t)
        { return true; };

        auto dstFilter = [&](uint32_t m) -> bool
        {
            const auto d = msgCreation[m];
            if (!(startDate < d && d < endDate))
                return false;

            const auto tb = msgTag.offset[m];
            const auto te = msgTag.offset[m + 1];
            for (auto e = tb; e < te; ++e)
                if (msgTag.value[e] == tagVid)
                    return true;
            return false;
        };

        const size_t dataset_size = personMsg.value.size();
        return CPU::TraversalCount(personMsg, 0, personNum, alwaysSrc, dstFilter, dataset_size);
    }

    static inline std::vector<uint32_t>
    interestBaseCPU_op(const EdgePack &interestBy, VID tagVid, uint32_t personNum)
    {
        std::vector<uint32_t> base(personNum, 0);

        auto trueFilter = [](VID)
        { return true; };
        auto process = [&base](VID, VID perVid)
        {
            base[perVid] += 100;
            return nullptr;
        };

        CPU::TraversalEdges(
            interestBy, tagVid, tagVid + 1,
            trueFilter, trueFilter, process, personNum);

        return base;
    }

    static inline std::vector<uint32_t>
    friendsScoreCPU_op(const EdgePack &knows,
                       const std::vector<uint32_t> &totalScore,
                       std::vector<uint32_t> &friendsScore,
                       uint32_t personNum)
    {
        CPU::TraversalRange(
            knows, 0, personNum,
            [&](uint32_t src, uint32_t db, uint32_t de) -> uint32_t
            {
                if (totalScore[src] == 0)
                    return 0u;

                uint32_t acc = 0;
                for (uint32_t i = db; i < de; ++i)
                    acc += totalScore[knows.value[i]];

                friendsScore[src] += acc;
                return acc;
            });

        return friendsScore;
    }

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        std::vector<uint32_t> cntPost;
        std::vector<uint32_t> cntCmt;
        std::vector<uint32_t> base;
        std::vector<uint32_t> totalScore;
        std::vector<uint32_t> friendsScore;
        DeviceVector<uint32_t> dCntPost;
        DeviceVector<uint32_t> dCntCmt;
        DeviceVector<uint32_t> dBase;
        DeviceVector<uint32_t> dTotal;
        DeviceVector<uint32_t> dFriends;
        DeviceVector<Result> dProj;
        DeviceVector<Result> dFiltered;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        const uint32_t personNum = graph.personNum;
        if (cfg.pool_optimization)
        {
            size_t coarse_in = (graph.personPost.value.size() + graph.personCmt.value.size()) * sizeof(VID);
            size_t coarse_peak = coarse_in + static_cast<size_t>(personNum) * sizeof(uint32_t) * 6;
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(coarse_peak, coarse_in);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        runtime.gpuStage.launch(graph, personNum, stageStream);

        runtime.cntPost.assign(personNum, 0u);
        runtime.cntCmt.assign(personNum, 0u);
        runtime.base.assign(personNum, 0u);
        runtime.totalScore.assign(personNum, 0u);
        runtime.friendsScore.assign(personNum, 0u);
        runtime.dBase.allocate(personNum, defaultStream);
        runtime.dTotal.allocate(personNum, defaultStream);
        runtime.dFriends.allocate(personNum, defaultStream);
    }

    inline void releaseRuntime(Runtime &runtime)
    {
        if (runtime.streams == nullptr)
        {
            return;
        }

        auto defaultHandle = runtime.streams->at(0);
        auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        runtime.dCntPost.free(defaultStream);
        runtime.dCntCmt.free(defaultStream);
        runtime.dBase.free(defaultStream);
        runtime.dTotal.free(defaultStream);
        runtime.dFriends.free(defaultStream);
        runtime.dProj.free(defaultStream);
        runtime.dFiltered.free(defaultStream);
        runtime.gpuStage.release(stageStream);
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &tagMap = graph.tagMap;

        const uint32_t personNum = graph.personNum;
        auto &person = graph.person;

        auto &interestBy = graph.interestBy;

        auto &post = graph.post;
        auto &comment = graph.comment;
        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        auto &postTag = graph.postTag;
        auto &cmtTag = graph.cmtTag;

        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;

        double t0 = timestamp();
        double mem_time = 0.0;
        auto &cntPost = runtime.cntPost;
        auto &cntCmt = runtime.cntCmt;
        auto &base = runtime.base;
        auto &totalScore = runtime.totalScore;
        auto &friendsScore = runtime.friendsScore;
        auto &gpuStage = runtime.gpuStage;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const VID tagVid = tagMap.at(param.tag);
            const Date startDate = param.startDate;
            const Date endDate = param.endDate;

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::Traversal,
                OperationType::Projection,
                OperationType::Traversal,
                OperationType::Projection,
                OperationType::Filter,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            const size_t post_edges = static_cast<size_t>(personPost.value.size());
            const size_t cmt_edges = static_cast<size_t>(personCmt.value.size());
            const size_t count_edges = post_edges > cmt_edges ? post_edges : cmt_edges;
            const size_t interest_edges =
                static_cast<size_t>(interestBy.offset[tagVid + 1] - interestBy.offset[tagVid]);
            const size_t knows_lg_edges = static_cast<size_t>(knowsLg.value.size());
            const size_t knows_sm_edges = static_cast<size_t>(knowsSm.value.size());
            const size_t knows_edges = knows_lg_edges > knows_sm_edges ? knows_lg_edges : knows_sm_edges;

            infos[0].src = static_cast<size_t>(personNum);
            infos[0].edges = count_edges;
            infos[0].atomic_process = false;

            infos[1].src = 1;
            infos[1].edges = interest_edges;
            infos[1].atomic_process = true;

            attachStagingProbe(infos[0], gpuStage.staging, 2 * personNum * sizeof(uint32_t),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipe1{{0, 1, 2}, gpuStage.stagedBytes + 2 * personNum * sizeof(uint32_t), DataComplexity::Simple};

            infos[3] = ScheduleInfo(gpuStage.stagedBytes + 2 * personNum * sizeof(uint32_t) + personNum * sizeof(ID), OperationType::Traversal, DataComplexity::Simple);
            infos[3].src = static_cast<size_t>(personNum);
            infos[3].edges = knows_edges;
            infos[3].atomic_process = true;
            attachStagingProbe(infos[3], gpuStage.staging, 2 * personNum * sizeof(uint32_t) + personNum * sizeof(ID),
                               static_cast<double>(cfg.copy_speed), defaultStream);

            attachStagingProbe(infos[4], gpuStage.staging, LIMIT * sizeof(Result),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec finalPipe{{4, 5, 6}, gpuStage.stagedBytes + LIMIT * sizeof(Result), DataComplexity::Simple};

            DynamicScheduler dyn(scheduler, plan, infos, {pipe1, finalPipe});

            // Stage 1: Count + Interest + TotalScore
            auto s_count = dyn.decideNext();
            Backend countBackend = s_count.backend;

            std::fill(cntPost.begin(), cntPost.end(), 0);
            std::fill(cntCmt.begin(), cntCmt.end(), 0);
            std::fill(base.begin(), base.end(), 0);

            if (countBackend == Backend::CPU)
            {
                // TraversalCount
                cntPost = countTaggedMsgsCPU_op(personPost, postTag, post.creationDate,
                                                tagVid, startDate, endDate, personNum);
                cntCmt = countTaggedMsgsCPU_op(personCmt, cmtTag, comment.creationDate,
                                               tagVid, startDate, endDate, personNum);

                // Interest base
                base = interestBaseCPU_op(interestBy, tagVid, personNum);

                // Total score
                totalScore = CPU::Projection<uint32_t>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return base[i] + cntPost[i] + cntCmt[i];
                    });

                dyn.commit(s_count, (size_t)personNum * sizeof(uint32_t) * 4);
            }
            else
            {
                if (s_count.waitBeforeExecute && s_count.waitFn)
                    s_count.waitFn();

                auto defaultHandle = streams.at(0);
                auto postHandle = streams.next();
                auto cmtHandle = streams.next();
                auto postStream = postHandle.stream;
                auto cmtStream = cmtHandle.stream;

                streams.wait_on(postHandle, gpuStage.staging.readyEvent);
                streams.wait_on(cmtHandle, gpuStage.staging.readyEvent);

                // 1) Count posts/comments with given tag and date
                auto postFilter = [date = gpuStage.postDate.data,
                                   toff = gpuStage.postTag.offsets.data,
                                   tdst = gpuStage.postTag.dst.data,
                                   tagVid, startDate, endDate] __device__(uint32_t m)
                {
                    const Date d = date[m];
                    if (!(startDate < d && d < endDate))
                        return false;
                    uint32_t b = toff[m];
                    uint32_t e = toff[m + 1];
                    for (uint32_t i = b; i < e; ++i)
                        if (tdst[i] == tagVid)
                            return true;
                    return false;
                };

                auto cmtFilter = [date = gpuStage.cmtDate.data,
                                  toff = gpuStage.cmtTag.offsets.data,
                                  tdst = gpuStage.cmtTag.dst.data,
                                  tagVid, startDate, endDate] __device__(uint32_t m)
                {
                    const Date d = date[m];
                    if (!(startDate < d && d < endDate))
                        return false;
                    uint32_t b = toff[m];
                    uint32_t e = toff[m + 1];
                    for (uint32_t i = b; i < e; ++i)
                        if (tdst[i] == tagVid)
                            return true;
                    return false;
                };

                GPU::TraversalCount<VID>(gpuStage.personPost, gpuStage.dPersons, postFilter, runtime.dCntPost, postStream);
                GPU::TraversalCount<VID>(gpuStage.personCmt, gpuStage.dPersons, cmtFilter, runtime.dCntCmt, cmtStream);

                auto postCountReady = streams.record_event(postHandle);
                auto cmtCountReady = streams.record_event(cmtHandle);

                // 2) Interest base on GPU via TraversalEdges
                cudaMemsetAsync(runtime.dBase.data, 0, personNum * sizeof(uint32_t), defaultStream);

                NullFilter trueSrc;
                NullFilter trueDst;

                auto interestProcess =
                    [out = runtime.dBase.data] __device__(uint32_t, uint32_t perVid)
                {
                    atomicAdd(out + perVid, 100u);
                };

                GPU::TraversalEdges<VID>(
                    gpuStage.interestBy,
                    static_cast<uint32_t>(tagVid), 1,
                    0, gpuStage.interestBy.dst.size(),
                    trueSrc, trueDst, interestProcess, defaultStream);

                // Ensure counts ready before using them in projection
                streams.wait_on(defaultHandle, postCountReady);
                streams.wait_on(defaultHandle, cmtCountReady);

                // 3) Total score on GPU
                GPU::Projection<uint32_t>(
                    personNum,
                    GPU::makeSelector(
                        [b = runtime.dBase.data,
                         p = runtime.dCntPost.data,
                         c = runtime.dCntCmt.data] __device__(uint32_t i) -> uint32_t
                        {
                            return b[i] + p[i] + c[i];
                        }),
                    runtime.dTotal, defaultStream);

                // Copy back to host for potential CPU next stage
                runtime.dCntPost.copyToHost(cntPost, defaultStream);
                runtime.dCntCmt.copyToHost(cntCmt, defaultStream);
                runtime.dBase.copyToHost(base, defaultStream);
                runtime.dTotal.copyToHost(totalScore, defaultStream);
                cudaStreamSynchronize(defaultStream);

                dyn.commit(s_count, (size_t)personNum * sizeof(uint32_t) * 4);
            }

            // Stage 2: Friends score
            auto s_neighbors = dyn.decideNext();
            Backend neighborBackend = s_neighbors.backend;

            std::fill(friendsScore.begin(), friendsScore.end(), 0);

            if (neighborBackend == Backend::CPU)
            {
                // Two TraversalRange ops + side-effect dense accumulation
                friendsScoreCPU_op(knowsLg, totalScore, friendsScore, personNum);
                friendsScoreCPU_op(knowsSm, totalScore, friendsScore, personNum);

                dyn.commit(s_neighbors, (size_t)personNum * sizeof(uint32_t));
            }
            else
            {
                if (s_neighbors.waitBeforeExecute && s_neighbors.waitFn)
                    s_neighbors.waitFn();
                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                // Upload totalScore
                runtime.dTotal.copyFromHost(totalScore.data(), personNum, 0, defaultStream);
                cudaMemsetAsync(runtime.dFriends.data, 0, personNum * sizeof(uint32_t), defaultStream);

                auto srcFilter = [arr = runtime.dTotal.data] __device__(uint32_t local_src)
                {
                    return arr[local_src] > 0u;
                };
                NullFilter dstFilter;

                auto process =
                    [out = runtime.dFriends.data,
                     score = runtime.dTotal.data] __device__(uint32_t local_src, uint32_t dst)
                {
                    atomicAdd(out + local_src, score[dst]);
                };

                GPU::TraversalEdges<VID>(
                    gpuStage.knowsLg, 0, personNum,
                    0, gpuStage.knowsLg.dst.size(),
                    srcFilter, dstFilter, process, defaultStream);

                GPU::TraversalEdges<VID>(
                    gpuStage.knowsSm, 0, personNum,
                    0, gpuStage.knowsSm.dst.size(),
                    srcFilter, dstFilter, process, defaultStream);

                runtime.dFriends.copyToHost(friendsScore, defaultStream);
                cudaStreamSynchronize(defaultStream);

                dyn.commit(s_neighbors, (size_t)personNum * sizeof(uint32_t));
            }

            // Stage 3: Final pipeline (Projection -> Filter -> TopK)
            auto s_pipe = dyn.decideNext();
            Backend pipeBackend = s_pipe.backend;

            std::vector<Result> results;

            if (pipeBackend == Backend::CPU)
            {
                struct Row
                {
                    VID p;
                    uint32_t s;
                    uint32_t fs;
                };

                // Projection
                auto rows = CPU::Projection<Row>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return Row{static_cast<VID>(i), totalScore[i], friendsScore[i]};
                    });

                // Filter
                auto filtered = CPU::Filter<Row>(
                    rows,
                    [](const Row &r)
                    { return r.s > 0u; });

                // Projection to final Result
                auto materialized = CPU::Projection<Result>(
                    static_cast<uint32_t>(filtered.size()),
                    [&](uint32_t i)
                    {
                        const auto &r = filtered[i];
                        return Result{person.id[r.p], r.s, r.fs};
                    });

                // TopK
                results = CPU::TopK(materialized, LIMIT);

                dyn.commit(s_pipe, (size_t)rows.size() * sizeof(Row) +
                                       (size_t)results.size() * sizeof(Result));
            }
            else
            {
                if (s_pipe.waitBeforeExecute && s_pipe.waitFn)
                    s_pipe.waitFn();
                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                runtime.dTotal.copyFromHost(totalScore.data(), personNum, 0, defaultStream);
                runtime.dFriends.copyFromHost(friendsScore.data(), personNum, 0, defaultStream);

                // Projection
                GPU::Projection<Result>(
                    personNum,
                    GPU::makeSelector(
                        [ids = gpuStage.personIds.data,
                         ts = runtime.dTotal.data,
                         fs = runtime.dFriends.data] __device__(uint32_t i) -> Result
                        {
                            return Result{ids[i], ts[i], fs[i]};
                        }),
                    runtime.dProj, defaultStream);

                // Filter
                GPU::Filter<Result>(
                    runtime.dProj,
                    GPU::makePredicate([] __device__(const Result &r)
                                       { return r.score > 0u; }),
                    runtime.dFiltered, defaultStream);

                // Ensure size is safe to read
                cudaStreamSynchronize(defaultStream);

                // TopK
                uint32_t k = std::min<uint32_t>(LIMIT, runtime.dFiltered.size());
                results.clear();
                if (k > 0)
                {
                    results.resize(k);
                    auto dTopK = GPU::TopK<Result>(runtime.dFiltered, k, defaultStream);
                    dTopK.copyToHost(results.data(), k, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                    dTopK.free(defaultStream);
                }

                dyn.commit(s_pipe, (size_t)results.size() * sizeof(Result));
            }

            printParam(pi, param);
            printResults(results);
        }

        double t1 = timestamp();
        return (t1 - t0) - mem_time;
    }

    inline double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params)
    {
        Runtime runtime;
        initRuntime(cfg, graph, runtime);
        double elapsed = hybrid_exec(cfg, scheduler, graph, params, runtime);
        releaseRuntime(runtime);
        return elapsed;
    }
} // namespace BI8
