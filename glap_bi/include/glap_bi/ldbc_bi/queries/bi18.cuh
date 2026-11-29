#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI18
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
        std::string csv_name = "bi-18" + a_b + ".csv";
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
namespace BI18
{

    static const int LIMIT = 20;

    struct Result
    {
        ID person1Id;
        ID person2Id;
        uint32_t mutualFriendCount;

        /* operator< for sorting by
         * mutualFriendCount ↓
         * person1.id ↑
         * person2.id ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (mutualFriendCount != other.mutualFriendCount)
                return mutualFriendCount > other.mutualFriendCount;
            else if (person1Id != other.person1Id)
                return person1Id < other.person1Id;
            else
                return person2Id < other.person2Id;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu,%lu,%u\n", result.person1Id, result.person2Id, result.mutualFriendCount);
        }
        printf("\n");
    }

    /* BI18: Friend recommendation
     * description:
     * For a given $tag, for each person1 interested in $tag, recommend new friends (person2) who
     *  • do not yet know person1
     *  • have at least one mutual friend with person1
     *  • are also interested in $tag.
     *
     * Rank Persons person2 based on the number of mutual friends with person1.
     */

}

namespace BI18
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    uint32_t countFast(BI::VID per1_vid, BI::VID per2_vid, BI::EdgeDatePack &knows1, BI::EdgeDatePack &knows2)
    {
        auto friend1_start = knows1.offset[per1_vid];
        auto friend1_end = knows1.offset[per1_vid + 1];
        auto friend2_start = knows2.offset[per2_vid];
        auto friend2_end = knows2.offset[per2_vid + 1];

        auto friend1_i = friend1_start;
        auto friend2_i = friend2_start;

        uint32_t count = 0;

        while (friend1_i < friend1_end && friend2_i < friend2_end)
        {
            auto friend1_vid = knows1.value[friend1_i];
            auto friend2_vid = knows2.value[friend2_i];

            if (friend1_vid == friend2_vid)
            {
                count++;
                friend1_i++;
                friend2_i++;
            }
            else if (friend1_vid < friend2_vid)
            {
                friend1_i++;
            }
            else
            {
                friend2_i++;
            }
        }

        return count;
    }

    // Assuming that per1_vid < per2_vid
    uint32_t countMutFriends(BI::VID per1_vid, BI::VID per2_vid, BI::Graph &graph)
    {
        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        uint32_t count = 0;

        auto friend1_start = knowsLg.offset[per1_vid];
        auto friend1_end = knowsLg.offset[per1_vid + 1];
        auto friend2_start = knowsLg.offset[per2_vid];
        auto friend2_end = knowsLg.offset[per2_vid + 1];
        for (auto friend1_i = friend1_start; friend1_i < friend1_end; friend1_i++)
        {
            auto friend1_vid = knowsLg.value[friend1_i];
            // Skip if person1 knows person2
            if (friend1_vid == per2_vid)
            {
                return 0;
            }
        }

        // Lg + Lg
        count += countFast(per1_vid, per2_vid, knowsLg, knowsLg);

        // Lg + Sm
        count += countFast(per1_vid, per2_vid, knowsLg, knowsSm);

        // Sm + Sm
        count += countFast(per1_vid, per2_vid, knowsSm, knowsSm);

        return count;
    }

    uint32_t countMutualFriends(BI::VID per1_vid, BI::VID per2_vid, BI::Graph &graph)
    {
        if (per1_vid < per2_vid)
        {
            return countMutFriends(per1_vid, per2_vid, graph);
        }
        else
        {
            return countMutFriends(per2_vid, per1_vid, graph);
        }
    }

    // Given m in [0, n*(n-1)/2), returns pair indices (i, j) with 0 <= i < j < n.
    inline void getCombinationsHost(uint32_t m, uint32_t n, uint32_t &i, uint32_t &j)
    {
        i = 0;
        while (m >= n - i - 1)
        {
            m -= (n - i - 1);
            ++i;
        }
        j = i + m + 1;
    }

    // Find combiantions of (i,j) with 0 <= m < n*(n-1)/2
    // m: idx, n: size, i: [0,n-2], j: [i+1,n-1]
    __device__ __forceinline__ void getCombinations(int m, int n, int &i, int &j)
    {
        // i: [0,n-2]
        i = 0;
        while (m >= n - i - 1)
        {
            m -= n - i - 1;
            i++;
        }
        // j
        j = i + m + 1;
    }

    // Determines if two individuals are friends based on their Vids.
    __device__ __forceinline__ bool isFriend(BI::VID per1_vid, BI::VID per2_vid, BI::EdgePackSoA knows1)
    {
        auto friend1_start = knows1.offset[per1_vid];
        auto friend1_end = knows1.offset[per1_vid + 1];

        for (auto friend1_i = friend1_start; friend1_i < friend1_end; friend1_i++)
        {
            if (knows1.value[friend1_i] == per2_vid)
            {
                return true;
            }
        }

        return false;
    }

    // Function to count the number of mutual friends between two individuals.
    __device__ __forceinline__ uint32_t cmf(BI::VID per1_vid, BI::VID per2_vid, BI::EdgePackSoA knows1, BI::EdgePackSoA knows2)
    {
        auto friend1_start = knows1.offset[per1_vid];
        auto friend1_end = knows1.offset[per1_vid + 1];
        auto friend2_start = knows2.offset[per2_vid];
        auto friend2_end = knows2.offset[per2_vid + 1];

        auto friend1_i = friend1_start;
        auto friend2_i = friend2_start;

        uint32_t count = 0;

        while (friend1_i < friend1_end && friend2_i < friend2_end)
        {
            auto friend1_vid = knows1.value[friend1_i];
            auto friend2_vid = knows2.value[friend2_i];

            if (friend1_vid == friend2_vid)
            {
                count++;
                friend1_i++;
                friend2_i++;
            }
            else if (friend1_vid < friend2_vid)
            {
                friend1_i++;
            }
            else
            {
                friend2_i++;
            }
        }

        return count;
    }

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> knowsLg;
        DeviceEdgeCSR<VID> knowsSm;
        DeviceEdgeCSR<VID> interestBy;
        DeviceVector<ID> personId;

        EdgePackSoA knowsLgView;
        EdgePackSoA knowsSmView;
        EdgePackSoA interestByView;
        ID *personIdPtr = nullptr;

        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            stagedBytes =
                (graph.knowsLg.offset.size() + graph.knowsSm.offset.size() + graph.interestBy.offset.size()) * sizeof(uint32_t) +
                (graph.knowsLg.value.size() + graph.knowsSm.value.size() + graph.interestBy.value.size()) * sizeof(VID) +
                static_cast<size_t>(graph.person.id.size()) * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            knowsLg.copyFromHost(graph.knowsLg.offset, graph.knowsLg.value, stageStream);
            knowsSm.copyFromHost(graph.knowsSm.offset, graph.knowsSm.value, stageStream);
            interestBy.copyFromHost(graph.interestBy.offset, graph.interestBy.value, stageStream);
            personId.copyFromHost(graph.person.id, stageStream);

            staging.markReady();

            knowsLgView.offset = knowsLg.offsets.data;
            knowsLgView.value = knowsLg.dst.data;
            knowsLgView.offsetCount = knowsLg.offsets.size();
            knowsLgView.valueCount = knowsLg.dst.size();

            knowsSmView.offset = knowsSm.offsets.data;
            knowsSmView.value = knowsSm.dst.data;
            knowsSmView.offsetCount = knowsSm.offsets.size();
            knowsSmView.valueCount = knowsSm.dst.size();

            interestByView.offset = interestBy.offsets.data;
            interestByView.value = interestBy.dst.data;
            interestByView.offsetCount = interestBy.offsets.size();
            interestByView.valueCount = interestBy.dst.size();

            personIdPtr = personId.data;
        }

        void release(cudaStream_t stream = 0)
        {
            knowsLg.free(stream);
            knowsSm.free(stream);
            interestBy.free(stream);
            personId.free(stream);
            staging.release(stream);
            stagedBytes = 0;
            personIdPtr = nullptr;
            knowsLgView = EdgePackSoA{};
            knowsSmView = EdgePackSoA{};
            interestByView = EdgePackSoA{};
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<Result> unordered;
        DeviceVector<Result> filtered;
        DeviceVector<Result> topUnordered;

        void reset(cudaStream_t stream)
        {
            unordered.resize(0, stream);
            filtered.resize(0, stream);
            topUnordered.resize(0, stream);
        }

        void release(cudaStream_t stream = 0)
        {
            unordered.free(stream);
            filtered.free(stream);
            topUnordered.free(stream);
        }
    };

    struct HostReusableBuffers
    {
        std::vector<Result> unordered;
        std::vector<Result> directed;
        std::vector<Result> output;

        void reset()
        {
            unordered.clear();
            directed.clear();
            output.clear();
        }
    };

    static const std::vector<Result> &executeCPUForTag(Graph &graph, VID tagVid, uint32_t per_start, uint32_t per_num, uint32_t limit, HostReusableBuffers &hostBuf)
    {
        using GLAP::CPU::Filter;
        using GLAP::CPU::Projection;
        using GLAP::CPU::TopK;

        hostBuf.reset();

        auto &person = graph.person;
        auto &interestBy = graph.interestBy;

        (void)tagVid;

        if (per_num < 2)
            return hostBuf.output;

        const uint32_t pairCount = per_num * (per_num - 1) / 2;

        auto unorderedPairs = Projection<Result>(
            pairCount,
            [&](uint32_t m) -> Result
            {
                uint32_t i, j;
                getCombinationsHost(m, per_num, i, j);

                VID per1_vid = interestBy.value[per_start + i];
                VID per2_vid = interestBy.value[per_start + j];

                uint32_t cnt = countMutualFriends(per1_vid, per2_vid, graph);

                ID pid1 = person.id[per1_vid];
                ID pid2 = person.id[per2_vid];
                if (pid1 < pid2)
                    return Result{pid1, pid2, cnt};
                else
                    return Result{pid2, pid1, cnt};
            });
        hostBuf.unordered.swap(unorderedPairs);

        auto filtered = Filter<Result>(
            hostBuf.unordered,
            [](const Result &r)
            {
                return r.mutualFriendCount > 0;
            });

        if (filtered.empty())
            return hostBuf.output;

        hostBuf.directed.clear();
        hostBuf.directed.reserve(filtered.size() * 2);

        for (const auto &r : filtered)
        {
            hostBuf.directed.push_back(r);
            hostBuf.directed.push_back(Result{r.person2Id, r.person1Id, r.mutualFriendCount});
        }

        auto topResults = TopK<Result>(hostBuf.directed, limit);
        hostBuf.output.swap(topResults);
        return hostBuf.output;
    }

    static const std::vector<Result> &executeGPUForTag(const GPUPipelineContext &gpuStage,
                                                       GPUReusableBuffers &gpuBuf,
                                                       HostReusableBuffers &hostBuf,
                                                       uint32_t per_start,
                                                       uint32_t per_num,
                                                       uint32_t limit,
                                                       cudaStream_t stream)
    {
        using GLAP::GPU::Filter;
        using GLAP::GPU::Projection;

        hostBuf.reset();
        gpuBuf.reset(stream);

        if (per_num < 2)
            return hostBuf.output;

        const uint32_t pairCount = per_num * (per_num - 1) / 2;

        auto d_personId = gpuStage.personIdPtr;
        auto d_interestVal = gpuStage.interestByView.value;
        auto d_knowsLg = gpuStage.knowsLgView;
        auto d_knowsSm = gpuStage.knowsSmView;

        Projection<Result>(
            pairCount,
            [per_num, per_start, d_personId, d_knowsLg, d_knowsSm, d_interestVal] __device__(uint32_t m) -> Result
            {
                int i = 0, j = 0;
                getCombinations(m, static_cast<int>(per_num), i, j);

                auto per1_vid = d_interestVal[per_start + i];
                auto per2_vid = d_interestVal[per_start + j];

                auto min_per = min(per1_vid, per2_vid);
                auto max_per = max(per1_vid, per2_vid);

                if (isFriend(min_per, max_per, d_knowsLg))
                {
                    return Result{0, 0, 0};
                }

                uint32_t cnt = 0;
                cnt += cmf(min_per, max_per, d_knowsLg, d_knowsLg);
                cnt += cmf(min_per, max_per, d_knowsLg, d_knowsSm);
                cnt += cmf(min_per, max_per, d_knowsSm, d_knowsSm);

                if (cnt == 0)
                {
                    return Result{0, 0, 0};
                }

                auto pid1 = d_personId[min_per];
                auto pid2 = d_personId[max_per];
                if (pid1 < pid2)
                    return Result{pid1, pid2, cnt};
                else
                    return Result{pid2, pid1, cnt};
            },
            gpuBuf.unordered, stream);

        Filter<Result>(
            gpuBuf.unordered,
            [] __device__(const Result &r)
            {
                return r.mutualFriendCount > 0;
            },
            gpuBuf.filtered, stream);

        cudaStreamSynchronize(stream);
        if (gpuBuf.filtered.size() == 0)
        {
            return hostBuf.output;
        }

        gpuBuf.topUnordered.free(stream);
        gpuBuf.topUnordered = GPU::TopK<Result>(gpuBuf.filtered, limit, stream);

        gpuBuf.topUnordered.copyToHost(hostBuf.unordered, stream);
        cudaStreamSynchronize(stream);

        hostBuf.directed.clear();
        hostBuf.directed.reserve(hostBuf.unordered.size() * 2);
        for (const auto &r : hostBuf.unordered)
        {
            hostBuf.directed.push_back(r);
            hostBuf.directed.push_back(Result{r.person2Id, r.person1Id, r.mutualFriendCount});
        }

        auto finalResults = GLAP::CPU::TopK<Result>(hostBuf.directed, limit);
        hostBuf.output.swap(finalResults);
        return hostBuf.output;
    }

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

        size_t graphInputBytes =
            (graph.knowsLg.offset.size() + graph.knowsSm.offset.size() + graph.interestBy.offset.size()) * sizeof(uint32_t) +
            (graph.knowsLg.value.size() + graph.knowsSm.value.size() + graph.interestBy.value.size()) * sizeof(VID) +
            static_cast<size_t>(graph.person.id.size()) * sizeof(ID);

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
        auto &interestBy = graph.interestBy;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        size_t graphInputBytes =
            (graph.knowsLg.offset.size() + graph.knowsSm.offset.size() + graph.interestBy.offset.size()) * sizeof(uint32_t) +
            (graph.knowsLg.value.size() + graph.knowsSm.value.size() + graph.interestBy.value.size()) * sizeof(VID) +
            static_cast<size_t>(graph.person.id.size()) * sizeof(ID);

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const auto tagVid = tagMap[param.tag];

            auto perRange = CPU::GetRangeFromIndex(interestBy, tagVid);
            uint32_t per_start = perRange.first;
            uint32_t per_end = perRange.second;
            uint32_t per_num = per_end - per_start;

            const std::vector<Result> *resultsPtr = nullptr;

            if (per_num < 2)
            {
                hostBuf.reset();
                printParam(pi, param);
                printResults(hostBuf.output);
                continue;
            }

            const uint32_t pairCount = per_num * (per_num - 1) / 2;
            size_t pairBytes = static_cast<size_t>(pairCount) * sizeof(Result);

            std::vector<OperationType> plan = {
                OperationType::Projection,
                OperationType::Filter,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());

            attachStagingProbe(infos[0], gpuStage.staging, gpuStage.stagedBytes,
                               static_cast<double>(cfg.copy_speed), defaultStream);

            PipelineSpec pipeline{{0, 1, 2}, pairBytes + gpuStage.stagedBytes, DataComplexity::Simple};

            DynamicScheduler dynSched(scheduler, plan, infos, {pipeline});
            auto schedDecision = dynSched.decideNext();

            if (schedDecision.backend == Backend::GPU)
            {
                if (schedDecision.waitBeforeExecute && schedDecision.waitFn)
                    schedDecision.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                resultsPtr = &executeGPUForTag(
                    gpuStage,
                    gpuBuf,
                    hostBuf,
                    per_start,
                    per_num,
                    LIMIT,
                    defaultStream);
            }
            else
            {
                resultsPtr = &executeCPUForTag(
                    graph,
                    tagVid,
                    per_start,
                    per_num,
                    LIMIT,
                    hostBuf);
            }

            dynSched.commit(schedDecision, resultsPtr->size() * sizeof(Result));

            printParam(pi, param);
            printResults(*resultsPtr);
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
} // namespace BI18
