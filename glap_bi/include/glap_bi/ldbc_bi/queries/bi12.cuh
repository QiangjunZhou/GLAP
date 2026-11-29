#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI12
{
    using namespace BI;

    // Param - startDate:DATE|lengthThreshold:INT|languages:STRING[]
    struct Param
    {
        Date startDate;
        uint32_t lengthThreshold;
        String languages;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-12" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            Date startDate = parseDate(fields[0]);
            uint32_t lengthThreshold = std::stoi(fields[1]);
            String languages = fields[2];
            params.emplace_back(Param{startDate, lengthThreshold, languages});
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
        printf("%d-Parameter: %s %d %s\n", pi, formatDate(param.startDate).c_str(), param.lengthThreshold, param.languages.c_str());
    }
}

/* Main function */
namespace BI12
{

    struct Result
    {
        uint32_t messageCount;
        uint32_t personCount;

        /* operator< for sorting by
         * personCount ↓
         * messageCount ↓
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (personCount != other.personCount)
                return personCount > other.personCount;
            else
                return messageCount > other.messageCount;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%u,%u\n", result.messageCount, result.personCount);
        }
        printf("\n");
    }

    /* BI12: How many persons have a given number of messages
     * description:
     * For each Person, count the number of Messages they made (messageCount).
     * Only count Messages with the following attributes:
     *     • Its content is not empty (and consequently, the imageFile attribute is empty for Posts).
     *     • Its creationDate is after $startDate (exclusive, equality is not allowed).
     *     • Its length is below the $lengthThreshold (exclusive, equality is not allowed).
     *     • It is written in any of the given $languages.
     *         – The language of a Post is defined by its language attribute.
     *         – The language of a Comment is that of the Post that
     *           initiates the thread where the Comment replies to.
     *     The Post and Comments in the reply tree’s path (from the Message to the Post)
     *     do not have to satisfy the constraints for content, length, and creationDate.
     *
     * For each messageCount value, count the number of Persons
     * with exactly messageCount Messages (with the required attributes).
     */

}

namespace BI12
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
        DeviceVector<DateTime> postDate;
        DeviceVector<uint32_t> postLength;
        DeviceVector<VID> postLang;
        DeviceVector<DateTime> cmtDate;
        DeviceVector<uint32_t> cmtLength;
        DeviceVector<VID> commentRootLang;
        DeviceVector<uint32_t> personList;

        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, const std::vector<VID> &commentRootLangHost, cudaStream_t stageStream)
        {
            const auto &personPostHost = graph.personPost;
            const auto &personCmtHost = graph.personCmt;

            stagedBytes =
                (personPostHost.offset.size() + personCmtHost.offset.size()) * sizeof(uint32_t) +
                (personPostHost.value.size() + personCmtHost.value.size()) * sizeof(uint32_t) +
                graph.post.creationDate.size() * sizeof(DateTime) +
                graph.post.length.size() * sizeof(uint32_t) +
                graph.post.language.size() * sizeof(VID) +
                graph.comment.creationDate.size() * sizeof(DateTime) +
                graph.comment.length.size() * sizeof(uint32_t) +
                commentRootLangHost.size() * sizeof(VID) +
                static_cast<size_t>(graph.personNum) * sizeof(uint32_t);

            staging.begin(stageStream, stagedBytes);

            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            personCmt.copyFromHost(personCmtHost.offset, personCmtHost.value, stageStream);
            postDate.copyFromHost(graph.post.creationDate, stageStream);
            postLength.copyFromHost(graph.post.length, stageStream);
            postLang.copyFromHost(graph.post.language, stageStream);
            cmtDate.copyFromHost(graph.comment.creationDate, stageStream);
            cmtLength.copyFromHost(graph.comment.length, stageStream);
            commentRootLang.copyFromHost(commentRootLangHost, stageStream);

            GPU::Projection<uint32_t>(
                graph.personNum,
                GPU::makeSelector([] __device__(uint32_t idx)
                                  { return idx; }),
                personList,
                stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            personPost.free(stream);
            personCmt.free(stream);
            postDate.free(stream);
            postLength.free(stream);
            postLang.free(stream);
            cmtDate.free(stream);
            cmtLength.free(stream);
            commentRootLang.free(stream);
            personList.free(stream);
            staging.release(stream);
            stagedBytes = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceArray<uint8_t> languageMask;
        DeviceVector<uint32_t> postCounts;
        DeviceVector<uint32_t> cmtCounts;
        DeviceVector<uint32_t> msgCounts;

        void ensureCapacity(uint32_t personCap, uint32_t langCap, cudaStream_t stream)
        {
            postCounts.resize(personCap, stream);
            cmtCounts.resize(personCap, stream);
            msgCounts.resize(personCap, stream);
            if (languageMask.data == nullptr)
                languageMask.allocate(langCap, stream);
        }

        void release(cudaStream_t stream = 0)
        {
            languageMask.free(stream);
            postCounts.free(stream);
            cmtCounts.free(stream);
            msgCounts.free(stream);
        }
    };

    struct HostReusableBuffers
    {
        GPU::PinnedHostBuffer<uint8_t> languageMask;
        std::vector<uint32_t> postCounts;
        std::vector<uint32_t> cmtCounts;
        std::vector<uint32_t> msgCounts;

        void ensureCapacity(size_t personCap, size_t langCap)
        {
            languageMask.allocate(langCap);
            postCounts.resize(personCap);
            cmtCounts.resize(personCap);
            msgCounts.resize(personCap);
        }

        void resetLanguageMask(size_t langCap)
        {
            std::fill(languageMask.begin(), languageMask.begin() + langCap, 0);
        }

        void release()
        {
            languageMask.free();
        }
    };

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        std::vector<VID> commentRootLangHost;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        HostReusableBuffers hostBuf;
        size_t graphInputBytes{0};
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        const auto personNum = graph.personNum;
        const auto cmtNum = graph.commentNum;
        const auto languageNum = graph.language.size();

        runtime.commentRootLangHost.assign(cmtNum, 0);
        const auto &postCmt = graph.postCmt;
        for (const auto &kv : postCmt.map)
        {
            VID postVid = kv.first;
            VID idx = kv.second;
            VID start = postCmt.offset[idx];
            VID len = postCmt.offset[idx + 1] - postCmt.offset[idx];
            VID lang = graph.post.language[postVid];
            for (VID i = 0; i < len; ++i)
            {
                runtime.commentRootLangHost[start + i] = lang;
            }
        }

        runtime.graphInputBytes =
            (graph.personPost.offset.size() + graph.personCmt.offset.size()) * sizeof(uint32_t) +
            (graph.personPost.value.size() + graph.personCmt.value.size()) * sizeof(uint32_t) +
            graph.post.creationDate.size() * sizeof(DateTime) +
            graph.post.length.size() * sizeof(uint32_t) +
            graph.post.language.size() * sizeof(VID) +
            graph.comment.creationDate.size() * sizeof(DateTime) +
            graph.comment.length.size() * sizeof(uint32_t) +
            runtime.commentRootLangHost.size() * sizeof(VID) +
            static_cast<size_t>(personNum) * sizeof(uint32_t);

        if (cfg.pool_optimization)
        {
            size_t traversalUpper = (graph.personPost.value.size() + graph.personCmt.value.size()) * sizeof(uint32_t);
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(runtime.graphInputBytes + traversalUpper, runtime.graphInputBytes);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;
        runtime.gpuStage.launch(graph, runtime.commentRootLangHost, stageStream);
        runtime.gpuBuf.ensureCapacity(personNum, languageNum, defaultStream);
        runtime.hostBuf.ensureCapacity(personNum, languageNum);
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

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &languageMap = graph.languageMap;
        const auto personNum = graph.personNum;
        const auto languageNum = graph.language.size();
        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;
        auto &commentRootLangHost = runtime.commentRootLangHost;
        const size_t graphInputBytes = runtime.graphInputBytes;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const Date startDate = param.startDate;
            const uint32_t lengthThreshold = param.lengthThreshold;

            auto languageStrs = split(param.languages, ';');
            hostBuf.resetLanguageMask(languageNum);
            for (const auto &lang : languageStrs)
            {
                VID vid;
                if (getHashMapValue(languageMap, lang, vid))
                {
                    hostBuf.languageMask[vid] = 1;
                }
            }

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::Projection,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            const size_t post_edges = static_cast<size_t>(graph.personPost.value.size());
            const size_t cmt_edges = static_cast<size_t>(graph.personCmt.value.size());
            const size_t traversal_edges = post_edges > cmt_edges ? post_edges : cmt_edges;
            infos[0].src = static_cast<size_t>(personNum);
            infos[0].edges = traversal_edges;
            infos[0].atomic_process = false;

            size_t countBytes = static_cast<size_t>(personNum) * sizeof(uint32_t);
            size_t msgBytes = countBytes;
            size_t groupBytes = msgBytes + graphInputBytes;
            size_t aggBytes = static_cast<size_t>(personNum) * sizeof(Result);

            // infos[0] = ScheduleInfo(graphInputBytes + countBytes, OperationType::Traversal, DataComplexity::Simple);
            attachStagingProbe(infos[0], gpuStage.staging, countBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipeCounts{{0, 1}, graphInputBytes + 2 * countBytes + msgBytes, DataComplexity::Simple};

            // infos[2] = ScheduleInfo(groupBytes, OperationType::GroupBy, DataComplexity::Simple);
            attachStagingProbe(infos[2], gpuStage.staging, aggBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipeAgg{{2, 3, 4}, groupBytes + aggBytes, DataComplexity::Simple};

            DynamicScheduler dynSched(scheduler, plan, infos, {pipeCounts, pipeAgg});

            auto s_counts = dynSched.decideNext();
            Backend countsBackend = s_counts.backend;

            bool countsOnDevice = false;
            bool countsOnHost = false;

            if (countsBackend == Backend::GPU)
            {
                if (s_counts.waitBeforeExecute && s_counts.waitFn)
                    s_counts.waitFn();

                auto postHandle = streams.next();
                auto cmtHandle = streams.next();
                auto postStream = postHandle.stream;
                auto cmtStream = cmtHandle.stream;

                streams.wait_on(postHandle, gpuStage.staging.readyEvent);
                streams.wait_on(cmtHandle, gpuStage.staging.readyEvent);

                gpuBuf.languageMask.copyFromHost(hostBuf.languageMask.data, static_cast<uint32_t>(languageNum), postStream);
                auto readyEvent = streams.record_event(postHandle);
                streams.wait_on(cmtHandle, readyEvent);

                auto postFilter = [mask = gpuBuf.languageMask.data,
                                   lang = gpuStage.postLang.data,
                                   len = gpuStage.postLength.data,
                                   date = gpuStage.postDate.data,
                                   start = startDate,
                                   thresh = lengthThreshold] __device__(uint32_t postVid)
                {
                    uint32_t l = len[postVid];
                    return l > 0 && l < thresh && date[postVid] > start && mask[lang[postVid]] != 0;
                };

                auto cmtFilter = [mask = gpuBuf.languageMask.data,
                                  lang = gpuStage.commentRootLang.data,
                                  len = gpuStage.cmtLength.data,
                                  date = gpuStage.cmtDate.data,
                                  start = startDate,
                                  thresh = lengthThreshold] __device__(uint32_t cmtVid)
                {
                    uint32_t l = len[cmtVid];
                    return l > 0 && l < thresh && date[cmtVid] > start && mask[lang[cmtVid]] != 0;
                };

                GPU::TraversalCount<VID>(gpuStage.personPost, gpuStage.personList, postFilter, gpuBuf.postCounts, postStream);
                GPU::TraversalCount<VID>(gpuStage.personCmt, gpuStage.personList, cmtFilter, gpuBuf.cmtCounts, cmtStream);

                auto postDone = streams.record_event(postHandle);
                auto cmtDone = streams.record_event(cmtHandle);
                streams.wait_on(defaultHandle, postDone);
                streams.wait_on(defaultHandle, cmtDone);

                GPU::Projection<uint32_t>(
                    personNum,
                    GPU::makeSelector([p = gpuBuf.postCounts.data, c = gpuBuf.cmtCounts.data] __device__(uint32_t idx)
                                      { return p[idx] + c[idx]; }),
                    gpuBuf.msgCounts,
                    defaultStream);

                countsOnDevice = true;
            }
            else
            {
                auto postFilter = [&](VID postVid)
                {
                    if (hostBuf.languageMask[graph.post.language[postVid]] == 0)
                        return false;
                    auto l = graph.post.length[postVid];
                    return l > 0 && l < lengthThreshold && graph.post.creationDate[postVid] > startDate;
                };

                auto cmtFilter = [&](VID cmtVid)
                {
                    if (hostBuf.languageMask[commentRootLangHost[cmtVid]] == 0)
                        return false;
                    auto l = graph.comment.length[cmtVid];
                    return l > 0 && l < lengthThreshold && graph.comment.creationDate[cmtVid] > startDate;
                };

                auto trueSrc = [](uint32_t)
                { return true; };

                hostBuf.postCounts = CPU::TraversalCount(graph.personPost, 0, personNum, trueSrc, postFilter, graph.personPost.value.size());
                hostBuf.cmtCounts = CPU::TraversalCount(graph.personCmt, 0, personNum, trueSrc, cmtFilter, graph.personCmt.value.size());

                hostBuf.msgCounts = CPU::Projection<uint32_t>(
                    personNum,
                    [&](uint32_t idx)
                    { return hostBuf.postCounts[idx] + hostBuf.cmtCounts[idx]; });

                countsOnHost = true;
            }

            dynSched.commit(s_counts, static_cast<size_t>(personNum) * sizeof(uint32_t));

            auto s_group = dynSched.decideNext();
            Backend groupBackend = s_group.backend;

            std::vector<Result> results;

            if (groupBackend == Backend::GPU)
            {
                if (!countsOnDevice)
                {
                    gpuBuf.msgCounts.copyFromHost(hostBuf.msgCounts, defaultStream);
                }

                auto groups = GPU::GroupBy<uint32_t, uint32_t>(
                    gpuBuf.msgCounts,
                    [] __device__(const uint32_t &cnt)
                    { return cnt; },
                    defaultStream);

                auto deviceAgg = GPU::makeAggregator(
                    [] __device__(uint32_t key, const uint32_t *, uint32_t n)
                    { return Result{key, n}; });

                DeviceVector<Result> d_grouped =
                    GPU::Aggregate<uint32_t, uint32_t, Result>(groups, deviceAgg, defaultStream);

                uint32_t k = d_grouped.size();
                if (k > 0)
                {
                    DeviceVector<Result> d_topk = GPU::TopK<Result>(d_grouped, k, defaultStream);
                    d_topk.copyToHost(results, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                    d_topk.free(defaultStream);
                }

                d_grouped.free(defaultStream);
                groups.free(defaultStream);
            }
            else
            {
                if (!countsOnHost)
                {
                    hostBuf.msgCounts.resize(personNum);
                    gpuBuf.msgCounts.copyToHost(hostBuf.msgCounts, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                    countsOnHost = true;
                }

                auto groups = CPU::GroupBy<uint32_t, uint32_t, std::hash<uint32_t>>(
                    hostBuf.msgCounts,
                    [](const uint32_t &cnt)
                    { return cnt; });

                auto aggregated = CPU::Aggregate<decltype(groups), Result>(
                    groups,
                    [](const uint32_t &msgCnt, const std::vector<uint32_t> &bucket)
                    {
                        return Result{msgCnt, static_cast<uint32_t>(bucket.size())};
                    });

                results = CPU::TopK(aggregated, aggregated.size());
            }

            dynSched.commit(s_group, results.size() * sizeof(Result));

            printParam(pi, param);
            printResults(results);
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
} // namespace BI12
