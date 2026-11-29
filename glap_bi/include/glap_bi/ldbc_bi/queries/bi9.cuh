#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI9
{
    using namespace BI;

    // Param - startDate:DATE|endDate:DATE
    struct Param
    {
        Date startDate;
        Date endDate;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-9" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            Date startDate = parseDate(fields[0]);
            Date endDate = parseDate(fields[1]);
            params.emplace_back(Param{startDate, endDate});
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
        printf("%d-Parameter: %s %s\n", pi, formatDate(param.startDate).c_str(), formatDate(param.endDate).c_str());
    }
}

/* Main function */
namespace BI9
{
    static const int LIMIT = 100;

    struct Result
    {
        ID personId;
        String firstName;
        String lastName;
        uint32_t threadCount;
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
            printf("\t%ld,%s,%s,%u,%u\n", result.personId, BI::csvEscape(result.firstName).c_str(), BI::csvEscape(result.lastName).c_str(),
                   result.threadCount, result.messageCount);
        }
        printf("\n");
    }

    /* BI9: Top thread initiators
     * description:
     * For each Person, count the number of Posts they created in the
     * time interval [$startDate, $endDate] (equivalent to the number of threads they initiated)
     * and the number of Messages in each of their (transitive) reply trees,
     * including the root Post of each tree.
     * When calculating Message counts only consider Messages created within the given time interval.
     * Return each Person, number of Posts they created, and the count of
     * all Messages that appeared in the reply trees (including the Post at the root of tree).
     */

}

namespace BI9
{
    using namespace GLAP;
    using namespace GLAP::Hybrid;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace BI;

    struct PersonAgg
    {
        VID personVid;
        ID personId;
        uint32_t threadCount;
        uint32_t messageCount;

        __host__ __device__ bool operator<(const PersonAgg &other) const
        {
            if (messageCount != other.messageCount)
                return messageCount > other.messageCount;
            return personId < other.personId;
        }
    };

    // GPU-side staging context so that static data can be copied once and reused
    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> personPost;
        DeviceVector<Date> postDate;
        DeviceVector<Date> cmtDate;
        RangeMapCUDA postCmt;
        DeviceVector<ID> personIds;

        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &personPostHost = graph.personPost;
            const auto &postHost = graph.post;
            const auto &commentHost = graph.comment;
            const auto &postCmtHost = graph.postCmt;
            const auto &personHost = graph.person;

            stagedBytes =
                personPostHost.offset.size() * sizeof(decltype(personPostHost.offset)::value_type) +
                personPostHost.value.size() * sizeof(decltype(personPostHost.value)::value_type) +
                postHost.creationDate.size() * sizeof(Date) +
                commentHost.creationDate.size() * sizeof(Date) +
                (postCmtHost.offset.size() + 1 + graph.postNum) * sizeof(VID) +
                personHost.id.size() * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            postDate.copyFromHost(postHost.creationDate, stageStream);
            cmtDate.copyFromHost(commentHost.creationDate, stageStream);
            postCmt.copyFromHost(postCmtHost, graph.postNum, stageStream);
            personIds.copyFromHost(personHost.id, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            personPost.free(stream);
            postDate.free(stream);
            cmtDate.free(stream);
            postCmt.free(stream);
            personIds.free(stream);
            staging.release(stream);
        }
    };

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        PinnedHostBuffer<uint32_t> threadCount;
        PinnedHostBuffer<uint32_t> msgCount;
        DeviceVector<uint32_t> dThreadCnt;
        DeviceVector<uint32_t> dMsgCnt;
        DeviceVector<PersonAgg> dAgg;
        DeviceVector<PersonAgg> dFiltered;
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
            size_t coarse_in = static_cast<size_t>(personNum) * sizeof(uint32_t) * 2;
            size_t coarse_peak = coarse_in * 2;
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(coarse_peak, coarse_in);
            GPU::HostMemPool::Instance().useCustomPool(coarse_in);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto defaultStream = runtime.streams->get_default_stream();
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        runtime.threadCount.allocate(personNum);
        runtime.msgCount.allocate(personNum);
        runtime.dThreadCnt.allocate(personNum, defaultStream);
        runtime.dMsgCnt.allocate(personNum, defaultStream);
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
        runtime.threadCount.free();
        runtime.msgCount.free();
        runtime.dThreadCnt.free(defaultStream);
        runtime.dMsgCnt.free(defaultStream);
        runtime.dAgg.free(defaultStream);
        runtime.dFiltered.free(defaultStream);
        runtime.gpuStage.release(stageStream);
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &personNum = graph.personNum;
        auto &person = graph.person;

        // auto &postNum = graph.postNum;
        auto &post = graph.post;
        auto &comment = graph.comment;
        auto &personPost = graph.personPost;
        auto &postCmt = graph.postCmt;

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = streams.get_default_stream();

        double t0 = timestamp();
        double mem_time = 0.0;
        auto &threadCount = runtime.threadCount;
        auto &msgCount = runtime.msgCount;
        auto &dThreadCnt = runtime.dThreadCnt;
        auto &dMsgCnt = runtime.dMsgCnt;
        auto &gpuStage = runtime.gpuStage;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const Date startDate = param.startDate;
            const Date endDate = param.endDate;

            const size_t counterBytes = (size_t)personNum * sizeof(uint32_t) * 2;
            const size_t aggBytes = (size_t)personNum * sizeof(PersonAgg);
            const size_t topkBytes = (size_t)LIMIT * sizeof(PersonAgg);

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::Projection,
                OperationType::Filter,
                OperationType::TopK};
            std::vector<ScheduleInfo> infos(plan.size());
            const size_t traversal_edges = static_cast<size_t>(personPost.value.size());
            infos[0].src = static_cast<size_t>(personNum);
            infos[0].edges = traversal_edges;
            infos[0].atomic_process = false;

            // infos[0] = ScheduleInfo(gpuStage.stagedBytes, OperationType::Traversal, DataComplexity::Simple);
            attachStagingProbe(infos[0], gpuStage.staging, aggBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipe{{0, 1, 2, 3}, gpuStage.stagedBytes + counterBytes + 2 * aggBytes + topkBytes, DataComplexity::Simple};

            DynamicScheduler dyn(scheduler, plan, infos, {pipe});

            auto s_pipe = dyn.decideNext();
            Backend pipeBackend = s_pipe.backend;

            // reset
            std::fill(threadCount.begin(), threadCount.end(), 0);
            std::fill(msgCount.begin(), msgCount.end(), 0);

            std::vector<Result> results;

            if (pipeBackend == Backend::CPU)
            {
                struct ThreadMsgPair
                {
                    uint32_t threadCnt;
                    uint32_t msgCnt;
                };

                CPU::TraversalRange(
                    personPost, 0, personNum,
                    [&](uint32_t perVid, uint32_t postBegin, uint32_t postEnd) -> ThreadMsgPair
                    {
                        uint32_t threadCnt = 0;
                        uint32_t msgCnt = 0;

                        for (uint32_t e = postBegin; e < postEnd; ++e)
                        {
                            VID postVid = personPost.value[e];
                            const Date pDate = post.creationDate[postVid];

                            if (startDate <= pDate && pDate <= endDate)
                            {
                                // Root post is in the interval -> new thread
                                ++threadCnt;
                                ++msgCnt; // root post

                                // Transitive reply tree is encoded in postCmt
                                VID cmtIdx;
                                if (postCmt.getMapValue(postVid, cmtIdx))
                                {
                                    auto cmtBegin = postCmt.offset[cmtIdx];
                                    auto cmtEnd = postCmt.offset[cmtIdx + 1];

                                    for (VID cmtVid = cmtBegin; cmtVid < cmtEnd; ++cmtVid)
                                    {
                                        const Date cDate = comment.creationDate[cmtVid];
                                        if (startDate <= cDate && cDate <= endDate)
                                            ++msgCnt;
                                    }
                                }
                            }
                        }

                        threadCount[perVid] = threadCnt;
                        msgCount[perVid] = msgCnt;
                        return ThreadMsgPair{threadCnt, msgCnt};
                    });

                // Build PersonAgg on CPU via Projection
                auto aggs = CPU::Projection<PersonAgg>(
                    personNum,
                    [&](uint32_t i)
                    {
                        return PersonAgg{
                            static_cast<VID>(i),
                            person.id[i],
                            threadCount[i],
                            msgCount[i]};
                    });

                // Filter out persons with no threads/messages
                auto nonZero = CPU::Filter<PersonAgg>(
                    aggs,
                    [](const PersonAgg &r)
                    {
                        return (r.threadCount > 0u) || (r.messageCount > 0u);
                    });

                // TopK on CPU
                auto topAgg = CPU::TopK(nonZero, LIMIT);

                // Final projection to Result (fill names) on CPU
                results.reserve(topAgg.size());
                for (const auto &r : topAgg)
                {
                    results.push_back(Result{
                        r.personId,
                        person.firstName.getStr(r.personVid),
                        person.lastName.getStr(r.personVid),
                        r.threadCount,
                        r.messageCount});
                }

                dyn.commit(s_pipe, (size_t)results.size() * sizeof(Result));
            }
            else
            {
                if (s_pipe.waitBeforeExecute && s_pipe.waitFn)
                    s_pipe.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);
                cudaMemsetAsync(dThreadCnt.data, 0, personNum * sizeof(uint32_t), defaultStream);
                cudaMemsetAsync(dMsgCnt.data, 0, personNum * sizeof(uint32_t), defaultStream);

                NullFilter srcFilter; // keep all persons
                NullFilter dstFilter; // keep all posts, filter in process

                auto process = [postDate = gpuStage.postDate.data,
                                cmtDate = gpuStage.cmtDate.data,
                                idx_plus_one = gpuStage.postCmt.idx_plus_one,
                                offsets = gpuStage.postCmt.offset,
                                threadArr = dThreadCnt.data,
                                msgArr = dMsgCnt.data,
                                startDate, endDate] __device__(uint32_t local_src, uint32_t postVid)
                {
                    const uint32_t perVid = local_src; // src_begin = 0

                    const Date pDate = postDate[postVid];
                    if (!(startDate <= pDate && pDate <= endDate))
                        return;

                    // Read-modify-write; one thread per person, so no race.
                    uint32_t t = threadArr[perVid];
                    uint32_t m = msgArr[perVid];

                    ++t; // this post starts a thread
                    ++m; // count the root post as a message

                    VID cmtIdx = idx_plus_one[postVid];
                    if (cmtIdx != 0)
                    {
                        uint32_t cmtBegin = offsets[cmtIdx];
                        uint32_t cmtEnd = offsets[cmtIdx + 1];
                        for (uint32_t cmtVid = cmtBegin; cmtVid < cmtEnd; ++cmtVid)
                        {
                            const Date cDate = cmtDate[cmtVid];
                            if (startDate <= cDate && cDate <= endDate)
                                ++m;
                        }
                    }

                    threadArr[perVid] = t;
                    msgArr[perVid] = m;
                };

                GPU::TraversalEdges<VID>(
                    gpuStage.personPost, 0, personNum, 0, gpuStage.personPost.dst.size(),
                    srcFilter, dstFilter, process, defaultStream);

                // Projection: i -> PersonAgg
                GPU::Projection<PersonAgg>(
                    personNum,
                    GPU::makeSelector(
                        [ids = gpuStage.personIds.data,
                         t = dThreadCnt.data,
                         m = dMsgCnt.data] __device__(uint32_t i) -> PersonAgg
                        {
                            return PersonAgg{
                                static_cast<VID>(i),
                                ids[i],
                                t[i],
                                m[i]};
                        }),
                    runtime.dAgg,
                    defaultStream);

                // Filter: keep persons with any activity
                GPU::Filter<PersonAgg>(
                    runtime.dAgg,
                    GPU::makePredicate(
                        [] __device__(const PersonAgg &r)
                        {
                            return (r.threadCount > 0u) || (r.messageCount > 0u);
                        }),
                    runtime.dFiltered,
                    defaultStream);
                // Ensure size is safe to read
                cudaStreamSynchronize(defaultStream);

                uint32_t k = std::min<uint32_t>(LIMIT, runtime.dFiltered.size());
                std::vector<PersonAgg> topAgg;
                topAgg.resize(k);
                if (k > 0)
                {
                    auto dTop = GPU::TopK(runtime.dFiltered, k, defaultStream);
                    dTop.copyToHost(topAgg, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                    dTop.free(defaultStream);
                }

                // Final projection to Result on CPU
                results.reserve(topAgg.size());
                for (const auto &r : topAgg)
                {
                    results.push_back(Result{
                        r.personId,
                        person.firstName.getStr(r.personVid),
                        person.lastName.getStr(r.personVid),
                        r.threadCount,
                        r.messageCount});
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
} // namespace BI9
