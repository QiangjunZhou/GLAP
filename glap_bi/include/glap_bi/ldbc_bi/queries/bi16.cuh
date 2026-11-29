#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI16
{
    using namespace BI;

    // Param - tagA:STRING|dateA:DATE|tagB:STRING|dateB:DATE|maxKnowsLimit:INT
    struct Param
    {
        LongString tagA;
        Date dateA;
        LongString tagB;
        Date dateB;
        uint32_t maxKnowsLimit;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-16" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString tagA = fields[0];
            Date dateA = parseDate(fields[1]);
            LongString tagB = fields[2];
            Date dateB = parseDate(fields[3]);
            uint32_t maxKnowsLimit = std::stoi(fields[4]);
            params.emplace_back(Param{tagA, dateA, tagB, dateB, maxKnowsLimit});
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
        printf("%d-Parameter: %s %s %s %s %d\n", pi, param.tagA.c_str(), formatDate(param.dateA).c_str(), param.tagB.c_str(), formatDate(param.dateB).c_str(), param.maxKnowsLimit);
    }
}

/* Main function */
namespace BI16
{
    static const int LIMIT = 20;

    struct Result
    {
        ID personId;
        uint32_t messageCountA;
        uint32_t messageCountB;

        /* operator< for sorting by
         * messageCountA +  messageCountB ↓
         * person.id ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (messageCountA + messageCountB != other.messageCountA + other.messageCountB)
                return messageCountA + messageCountB > other.messageCountA + other.messageCountB;
            else
                return personId < other.personId;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu,%u,%u\n", result.personId, result.messageCountA, result.messageCountB);
        }
        printf("\n");
    }

    /* BI16: Fake news detection
     * description:
     * Given two Tag/date pairs ($tagA/$dateA and $tagB/$dateB), for each pair $tagX/$dateX:
     *  • Create an induced subgraph between Persons where for each pair of Persons person1/person2,
     *    both have created a Message on the day of $dateX with Tag $tagX.
     *  • In the induced subgraph, only keep pairs of Persons who have
     *    at most maxKnowsLimit friends (in the induced subgraph).
     *  • For these Persons, count the number of Messages created on $dateX with Tag $tagX.
     *
     * Return Persons who had at least one Messages for both $tagA/$dateA and $tagB/$dateB
     * ranked by their total number of Messages (descending).
     */

}

namespace BI16
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // Full row used in GPU final pipeline.
    struct RowFull
    {
        ID personId;
        uint32_t cntA;
        uint32_t cntB;
        uint32_t degA;
        uint32_t degB;
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> personPost;
        DeviceEdgeCSR<VID> personCmt;
        DeviceEdgeCSR<VID> postTag;
        DeviceEdgeCSR<VID> cmtTag;
        DeviceEdgeCSR<VID> knowsLg;
        DeviceEdgeCSR<VID> knowsSm;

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

            postDate.copyFromHost(postHost.creationDate, stageStream);
            cmtDate.copyFromHost(commentHost.creationDate, stageStream);
            personIds.copyFromHost(personHost.id, stageStream);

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

            postDate.free(stream);
            cmtDate.free(stream);
            personIds.free(stream);
            dPersons.free(stream);

            staging.release(stream);
        }
    };

    // Reusable device buffers across parameters
    struct GPUReusableBuffers
    {
        DeviceVector<uint32_t> cntPostA, cntCmtA, cntPostB, cntCmtB;
        DeviceVector<uint32_t> msgCntA, msgCntB;
        DeviceVector<uint32_t> degA, degB;
        DeviceVector<RowFull> rows, filtered;
        DeviceVector<Result> candidates, topk;

        void free(cudaStream_t stream = 0)
        {
            cntPostA.free(stream);
            cntCmtA.free(stream);
            cntPostB.free(stream);
            cntCmtB.free(stream);
            msgCntA.free(stream);
            msgCntB.free(stream);
            degA.free(stream);
            degB.free(stream);
            rows.free(stream);
            filtered.free(stream);
            candidates.free(stream);
            topk.free(stream);
        }
    };

    // CPU helper: per-person count of messages with a given (tag, date range)
    static std::vector<uint32_t>
    countTaggedMsgsCPU(const EdgePack &personMsg,
                       const EdgePack &msgTag,
                       const std::vector<Date> &msgCreation,
                       VID tagVid, Date startDate, Date endDate,
                       uint32_t personNum)
    {
        auto alwaysSrc = [](uint32_t)
        { return true; };

        auto dstFilter = [&](uint32_t m) -> bool
        {
            const auto d = msgCreation[m];
            if (!(startDate <= d && d < endDate))
                return false;

            const auto tb = msgTag.offset[m];
            const auto te = msgTag.offset[m + 1];
            for (auto e = tb; e < te; ++e)
            {
                if (msgTag.value[e] == tagVid)
                    return true;
            }
            return false;
        };

        const size_t dataset_size = personMsg.value.size();
        return CPU::TraversalCount(personMsg, 0, personNum, alwaysSrc, dstFilter, dataset_size);
    }

    // GPU helper: per-person count of messages with a given (tag, date range)
    static void countTaggedMsgsGPU(const DeviceEdgeCSR<VID> &dPersonMsg,
                                   const DeviceEdgeCSR<VID> &dMsgTag,
                                   const DeviceVector<Date> &dMsgDate,
                                   VID tagVid, Date startDate, Date endDate,
                                   DeviceVector<uint32_t> &dOutCounts,
                                   const DeviceVector<uint32_t> &dSrc,
                                   cudaStream_t stream)
    {
        auto dstFilter = [date = dMsgDate.data,
                          toff = dMsgTag.offsets.data,
                          tdst = dMsgTag.dst.data,
                          tagVid,
                          startDate,
                          endDate] __device__(uint32_t m)
        {
            const Date d = date[m];
            if (!(startDate <= d && d < endDate))
                return false;

            uint32_t b = toff[m];
            uint32_t e = toff[m + 1];
            for (uint32_t i = b; i < e; ++i)
            {
                if (tdst[i] == tagVid)
                    return true;
            }
            return false;
        };

        GPU::TraversalCount<VID>(dPersonMsg, dSrc, dstFilter, dOutCounts, stream);
    }

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers deviceBufs;
        std::vector<uint32_t> msgCountA;
        std::vector<uint32_t> msgCountB;
        std::vector<uint32_t> degA;
        std::vector<uint32_t> degB;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto personNum = graph.personNum;
        if (cfg.pool_optimization)
        {
            size_t coarse_in = (graph.personPost.value.size() + graph.personCmt.value.size()) * sizeof(VID);
            size_t coarse_peak = coarse_in + static_cast<size_t>(personNum) * sizeof(uint32_t) * 8;
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(coarse_peak, coarse_in);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : runtime.streams->at(0).stream;
        runtime.gpuStage.launch(graph, personNum, stageStream);
        runtime.msgCountA.assign(personNum, 0u);
        runtime.msgCountB.assign(personNum, 0u);
        runtime.degA.assign(personNum, 0u);
        runtime.degB.assign(personNum, 0u);
    }

    inline void releaseRuntime(Runtime &runtime)
    {
        if (runtime.streams == nullptr)
        {
            return;
        }

        auto defaultStream = runtime.streams->at(0).stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultStream;
        runtime.gpuStage.release(stageStream);
        runtime.deviceBufs.free(defaultStream);
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &tagMap = graph.tagMap;

        auto personNum = graph.personNum;
        auto &person = graph.person;

        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        auto &post = graph.post;
        auto &comment = graph.comment;

        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        auto &postTag = graph.postTag;
        auto &cmtTag = graph.cmtTag;

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;

        double t0 = timestamp();
        double mem_time = 0.0;
        auto &msgCountA = runtime.msgCountA;
        auto &msgCountB = runtime.msgCountB;
        auto &degA = runtime.degA;
        auto &degB = runtime.degB;
        auto &gpuStage = runtime.gpuStage;
        auto &deviceBufs = runtime.deviceBufs;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const VID tagA = tagMap.at(param.tagA);
            const VID tagB = tagMap.at(param.tagB);
            const Date dateA = param.dateA;
            const Date dateB = param.dateB;
            const Date dateAEnd = addDays(dateA, 1);
            const Date dateBEnd = addDays(dateB, 1);
            const uint32_t maxKnowsLimit = param.maxKnowsLimit;

            std::fill(msgCountA.begin(), msgCountA.end(), 0);
            std::fill(msgCountB.begin(), msgCountB.end(), 0);
            std::fill(degA.begin(), degA.end(), 0);
            std::fill(degB.begin(), degB.end(), 0);

            std::vector<OperationType> plan = {
                OperationType::Traversal, // tag message counting
                OperationType::Projection,
                OperationType::Traversal, // induced-degree counting
                OperationType::Projection,
                OperationType::Filter,
                OperationType::Projection,
                OperationType::TopK};
            std::vector<ScheduleInfo> infos(plan.size());
            const size_t post_edges = static_cast<size_t>(personPost.value.size());
            const size_t cmt_edges = static_cast<size_t>(personCmt.value.size());
            const size_t msg_edges = post_edges > cmt_edges ? post_edges : cmt_edges;
            const size_t knows_lg_edges = static_cast<size_t>(knowsLg.value.size());
            const size_t knows_sm_edges = static_cast<size_t>(knowsSm.value.size());
            const size_t knows_edges = knows_lg_edges > knows_sm_edges ? knows_lg_edges : knows_sm_edges;

            infos[0].src = static_cast<size_t>(personNum);
            infos[0].edges = msg_edges;
            infos[0].atomic_process = false;
            infos[2].src = static_cast<size_t>(personNum);
            infos[2].edges = knows_edges;
            infos[2].atomic_process = true;

            attachStagingProbe(infos[0], gpuStage.staging, 2 * personNum * sizeof(uint32_t),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec msgPipe{{0, 1}, gpuStage.stagedBytes + 2 * personNum * sizeof(uint32_t), DataComplexity::Simple};

            attachStagingProbe(infos[2], gpuStage.staging, LIMIT * sizeof(Result),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec finalPipe{{2, 3, 4, 5, 6}, gpuStage.stagedBytes + 4 * personNum * sizeof(uint32_t) + LIMIT * sizeof(Result), DataComplexity::Simple};

            DynamicScheduler dyn(scheduler, plan, infos, {msgPipe, finalPipe});

            auto s_msg = dyn.decideNext();
            Backend backendMsg = s_msg.backend;

            bool msgCountsOnDevice = false;

            if (backendMsg == Backend::CPU)
            {
                // tagA
                auto cntPostA = countTaggedMsgsCPU(
                    personPost, postTag, post.creationDate,
                    tagA, dateA, dateAEnd, personNum);
                auto cntCmtA = countTaggedMsgsCPU(
                    personCmt, cmtTag, comment.creationDate,
                    tagA, dateA, dateAEnd, personNum);

                msgCountA = CPU::Projection<uint32_t>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return cntPostA[i] + cntCmtA[i];
                    });

                // tagB
                auto cntPostB = countTaggedMsgsCPU(
                    personPost, postTag, post.creationDate,
                    tagB, dateB, dateBEnd, personNum);
                auto cntCmtB = countTaggedMsgsCPU(
                    personCmt, cmtTag, comment.creationDate,
                    tagB, dateB, dateBEnd, personNum);

                msgCountB = CPU::Projection<uint32_t>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return cntPostB[i] + cntCmtB[i];
                    });

                size_t mem_bytes = (cntPostA.size() + cntCmtA.size() +
                                    cntPostB.size() + cntCmtB.size() +
                                    msgCountA.size() + msgCountB.size()) *
                                   sizeof(uint32_t);
                dyn.commit(s_msg, mem_bytes);
            }
            else
            {
                // GPU path for message counting
                if (s_msg.waitBeforeExecute && s_msg.waitFn)
                    s_msg.waitFn();

                auto defaultHandle = streams.at(0);
                auto postHandle = streams.next();
                auto cmtHandle = streams.next();
                auto postStream = postHandle.stream;
                auto cmtStream = cmtHandle.stream;

                streams.wait_on(postHandle, gpuStage.staging.readyEvent);
                streams.wait_on(cmtHandle, gpuStage.staging.readyEvent);

                // tagA
                countTaggedMsgsGPU(gpuStage.personPost, gpuStage.postTag, gpuStage.postDate,
                                   tagA, dateA, dateAEnd,
                                   deviceBufs.cntPostA, gpuStage.dPersons, postStream);
                countTaggedMsgsGPU(gpuStage.personCmt, gpuStage.cmtTag, gpuStage.cmtDate,
                                   tagA, dateA, dateAEnd,
                                   deviceBufs.cntCmtA, gpuStage.dPersons, cmtStream);

                auto postReadyA = streams.record_event(postHandle);
                auto cmtReadyA = streams.record_event(cmtHandle);
                streams.wait_on(defaultHandle, postReadyA);
                streams.wait_on(defaultHandle, cmtReadyA);

                GPU::Projection<uint32_t>(
                    personNum,
                    GPU::makeSelector(
                        [p = deviceBufs.cntPostA.data, c = deviceBufs.cntCmtA.data] __device__(uint32_t i)
                        {
                            return p[i] + c[i];
                        }),
                    deviceBufs.msgCntA, defaultStream);

                // tagB (reuse streams)
                countTaggedMsgsGPU(gpuStage.personPost, gpuStage.postTag, gpuStage.postDate,
                                   tagB, dateB, dateBEnd,
                                   deviceBufs.cntPostB, gpuStage.dPersons, postStream);
                countTaggedMsgsGPU(gpuStage.personCmt, gpuStage.cmtTag, gpuStage.cmtDate,
                                   tagB, dateB, dateBEnd,
                                   deviceBufs.cntCmtB, gpuStage.dPersons, cmtStream);

                auto postReadyB = streams.record_event(postHandle);
                auto cmtReadyB = streams.record_event(cmtHandle);
                streams.wait_on(defaultHandle, postReadyB);
                streams.wait_on(defaultHandle, cmtReadyB);

                GPU::Projection<uint32_t>(
                    personNum,
                    GPU::makeSelector(
                        [p = deviceBufs.cntPostB.data, c = deviceBufs.cntCmtB.data] __device__(uint32_t i)
                        {
                            return p[i] + c[i];
                        }),
                    deviceBufs.msgCntB, defaultStream);

                // Copy to host for later stages
                deviceBufs.msgCntA.copyToHost(msgCountA, defaultStream);
                deviceBufs.msgCntB.copyToHost(msgCountB, defaultStream);
                cudaStreamSynchronize(defaultStream);

                size_t mem_bytes = (size_t)personNum * sizeof(uint32_t) * 6;
                dyn.commit(s_msg, mem_bytes);

                msgCountsOnDevice = true;
            }

            auto s_final = dyn.decideNext();
            Backend backendFinal = s_final.backend;

            std::vector<Result> results;

            if (backendFinal == Backend::CPU)
            {
                // Degrees on induced subgraphs for both tags
                auto srcFilterA = [&](uint32_t v)
                {
                    return msgCountA[v] > 0;
                };
                auto dstFilterA = [&](uint32_t v)
                {
                    return msgCountA[v] > 0;
                };

                auto degLgA = CPU::TraversalCount(
                    knowsLg, 0, personNum,
                    srcFilterA, dstFilterA,
                    knowsLg.value.size());
                auto degSmA = CPU::TraversalCount(
                    knowsSm, 0, personNum,
                    srcFilterA, dstFilterA,
                    knowsSm.value.size());

                degA = CPU::Projection<uint32_t>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return degLgA[i] + degSmA[i];
                    });

                auto srcFilterB = [&](uint32_t v)
                {
                    return msgCountB[v] > 0;
                };
                auto dstFilterB = [&](uint32_t v)
                {
                    return msgCountB[v] > 0;
                };

                auto degLgB = CPU::TraversalCount(
                    knowsLg, 0, personNum,
                    srcFilterB, dstFilterB,
                    knowsLg.value.size());
                auto degSmB = CPU::TraversalCount(
                    knowsSm, 0, personNum,
                    srcFilterB, dstFilterB,
                    knowsSm.value.size());

                degB = CPU::Projection<uint32_t>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return degLgB[i] + degSmB[i];
                    });

                struct Row
                {
                    VID p;
                    uint32_t cntA;
                    uint32_t cntB;
                    uint32_t degA;
                    uint32_t degB;
                };

                auto rows = CPU::Projection<Row>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return Row{
                            static_cast<VID>(i),
                            msgCountA[i],
                            msgCountB[i],
                            degA[i],
                            degB[i]};
                    });

                auto filtered = CPU::Filter<Row>(
                    rows,
                    [maxKnowsLimit](const Row &r)
                    {
                        bool okA = (r.cntA > 0u) && (r.degA <= maxKnowsLimit);
                        bool okB = (r.cntB > 0u) && (r.degB <= maxKnowsLimit);
                        return okA && okB;
                    });

                auto materialized = CPU::Projection<Result>(
                    static_cast<uint32_t>(filtered.size()),
                    [&](uint32_t i)
                    {
                        const auto &r = filtered[i];
                        return Result{person.id[r.p], r.cntA, r.cntB};
                    });

                results = CPU::TopK<Result>(materialized, LIMIT);

                size_t mem_bytes =
                    (degA.size() + degB.size()) * sizeof(uint32_t) +
                    (size_t)personNum * sizeof(uint32_t) * 4 +
                    results.size() * sizeof(Result);
                dyn.commit(s_final, mem_bytes);
            }
            else
            {
                if (s_final.waitBeforeExecute && s_final.waitFn)
                    s_final.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                if (!msgCountsOnDevice)
                {
                    deviceBufs.msgCntA.copyFromHost(msgCountA, defaultStream);
                    deviceBufs.msgCntB.copyFromHost(msgCountB, defaultStream);
                    msgCountsOnDevice = true;
                }

                deviceBufs.degA.allocate(personNum, defaultStream);
                cudaMemsetAsync(deviceBufs.degA.data, 0, personNum * sizeof(uint32_t), defaultStream);
                deviceBufs.degB.allocate(personNum, defaultStream);
                cudaMemsetAsync(deviceBufs.degB.data, 0, personNum * sizeof(uint32_t), defaultStream);

                // tagA filters
                auto srcFilterA = [msg = deviceBufs.msgCntA.data, src_begin = 0u] __device__(uint32_t local_src)
                {
                    return msg[src_begin + local_src] > 0u;
                };
                NullFilter dstFilterA;
                auto processA = [deg = deviceBufs.degA.data,
                                 msg = deviceBufs.msgCntA.data,
                                 src_begin = 0u] __device__(uint32_t local_src, uint32_t dst)
                {
                    if (msg[dst] > 0u)
                    {
                        atomicAdd(deg + (src_begin + local_src), 1u);
                    }
                };

                // tagB filters
                auto srcFilterB = [msg = deviceBufs.msgCntB.data, src_begin = 0u] __device__(uint32_t local_src)
                {
                    return msg[src_begin + local_src] > 0u;
                };
                NullFilter dstFilterB;
                auto processB = [deg = deviceBufs.degB.data,
                                 msg = deviceBufs.msgCntB.data,
                                 src_begin = 0u] __device__(uint32_t local_src, uint32_t dst)
                {
                    if (msg[dst] > 0u)
                    {
                        atomicAdd(deg + (src_begin + local_src), 1u);
                    }
                };

                // Accumulate degrees from both knowsLg and knowsSm.
                GPU::TraversalEdges<VID>(gpuStage.knowsLg, 0, personNum, 0, gpuStage.knowsLg.dst.size(), srcFilterA, dstFilterA, processA, defaultStream);
                GPU::TraversalEdges<VID>(gpuStage.knowsSm, 0, personNum, 0, gpuStage.knowsSm.dst.size(), srcFilterA, dstFilterA, processA, defaultStream);

                GPU::TraversalEdges<VID>(gpuStage.knowsLg, 0, personNum, 0, gpuStage.knowsLg.dst.size(), srcFilterB, dstFilterB, processB, defaultStream);
                GPU::TraversalEdges<VID>(gpuStage.knowsSm, 0, personNum, 0, gpuStage.knowsSm.dst.size(), srcFilterB, dstFilterB, processB, defaultStream);

                // Projection: build full rows on device
                GPU::Projection<RowFull>(
                    personNum,
                    GPU::makeSelector(
                        [ids = gpuStage.personIds.data,
                         cA = deviceBufs.msgCntA.data,
                         cB = deviceBufs.msgCntB.data,
                         gA = deviceBufs.degA.data,
                         gB = deviceBufs.degB.data] __device__(uint32_t i) -> RowFull
                        {
                            return RowFull{ids[i], cA[i], cB[i], gA[i], gB[i]};
                        }),
                    deviceBufs.rows, defaultStream);

                // Filter by message counts and degree limits
                GPU::Filter<RowFull>(
                    deviceBufs.rows,
                    GPU::makePredicate(
                        [maxKnowsLimit] __device__(const RowFull &r)
                        {
                            bool okA = (r.cntA > 0u) && (r.degA <= maxKnowsLimit);
                            bool okB = (r.cntB > 0u) && (r.degB <= maxKnowsLimit);
                            return okA && okB;
                        }),
                    deviceBufs.filtered,
                    defaultStream);

                cudaStreamSynchronize(defaultStream);
                uint32_t nFiltered = deviceBufs.filtered.size();

                if (nFiltered > 0)
                {
                    // Project to final Result
                    GPU::Projection<Result>(
                        nFiltered,
                        GPU::makeSelector(
                            [rows = deviceBufs.filtered.data] __device__(uint32_t i)
                            {
                                const RowFull &r = rows[i];
                                return Result{r.personId, r.cntA, r.cntB};
                            }),
                        deviceBufs.candidates,
                        defaultStream);

                    uint32_t k = std::min<uint32_t>(LIMIT, deviceBufs.candidates.size());
                    if (k > 0)
                    {
                        deviceBufs.topk.free(defaultStream);
                        deviceBufs.topk = GPU::TopK<Result>(deviceBufs.candidates, k, defaultStream);
                        results.resize(k);
                        deviceBufs.topk.copyToHost(results.data(), k, defaultStream);
                    }
                }

                cudaStreamSynchronize(defaultStream);
                size_t mem_bytes = (size_t)personNum * sizeof(uint32_t) * 4 + results.size() * sizeof(Result);
                dyn.commit(s_final, mem_bytes);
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
} // namespace BI16
