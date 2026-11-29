#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI11
{
    using namespace BI;

    // Param - country:STRING|startDate:DATE|endDate:DATE
    struct Param
    {
        String country;
        Date startDate;
        Date endDate;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-11" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            String country = fields[0];
            Date startDate = stoDate(fields[1]);
            Date endDate = stoDate(fields[2]);
            params.emplace_back(Param{country, startDate, endDate});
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
        printf("%d-Parameter: %s %s %s\n", pi,
               param.country.c_str(), formatDate(param.startDate).c_str(), formatDate(param.endDate).c_str());
    }
}

/* Main function */
namespace BI11
{

    struct Result
    {
        uint64_t count;
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu\n", result.count);
        }
        printf("\n");
    }

    /* BI11: Friend triangles
     * description:
     * For a given $country, count all the distinct triples of Persons such that:
     *   • personA is friend of personB,
     *   • personB is friend of personC,
     *   • personC is friend of personA,
     * and these friendships were created in the range [$startDate, $endDate].
     *
     * Distinct means that given a triple t1 in the result set R of all qualified triples,
     * there is no triple t2 in R such that t1 and t2 have the same set of elements.
     */

}

namespace BI11
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // optimized version of binary search: [start, end)
    // Function to perform a binary search on a sorted array within a CUDA device
    // Returns true if the value is found, and sets the idx to the index of the found value
    // Parameters:
    //   idx: Reference to the index where the value is found (output)
    //   value: The value to search for in the array
    //   arr: Pointer to the sorted array
    //   start: Starting index of the search range
    //   end: Ending index of the search range (exclusive)
    __device__ bool binarySearchIdx(uint32_t &idx, uint32_t value, uint32_t *arr, uint32_t start, uint32_t end)
    {
        int left = start, right = end - 1;
        while (left <= right)
        {
            int mid = left + ((right - left) >> 1);
            uint32_t midVal = arr[mid];
            if (midVal == value)
            {
                idx = mid;
                return true;
            }
            left = (midVal < value) ? mid + 1 : left;
            right = (midVal > value) ? mid - 1 : right;
        }
        return false;
    }

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> knows;
        DeviceVector<Date> creationDate;
        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &knowsLg = graph.knowsLg;

            stagedBytes =
                knowsLg.offset.size() * sizeof(uint32_t) +
                knowsLg.value.size() * sizeof(VID) +
                knowsLg.creationDate.size() * sizeof(Date);

            staging.begin(stageStream, stagedBytes);

            knows.copyFromHost(knowsLg.offset, knowsLg.value, stageStream);
            creationDate.copyFromHost(knowsLg.creationDate, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            knows.free(stream);
            creationDate.free(stream);
            staging.release(stream);
            stagedBytes = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<uint8_t> inCountryMask;
        DeviceArray<uint64_t> triangleCount;

        void ensureCapacity(uint32_t personNum, cudaStream_t stream)
        {
            inCountryMask.resize(personNum, stream);
            if (triangleCount.data == nullptr)
            {
                triangleCount.allocate(1, stream);
            }
        }

        void resetCounter(cudaStream_t stream)
        {
            if (triangleCount.data)
                cudaMemsetAsync(triangleCount.data, 0, sizeof(uint64_t), stream);
        }

        void release(cudaStream_t stream = 0)
        {
            inCountryMask.free(stream);
            triangleCount.free(stream);
        }
    };

    struct HostReusableBuffers
    {
        GPU::PinnedHostBuffer<uint8_t> inCountryMask;
        std::vector<VID> cityBuf;
        std::vector<VID> personBuf;

        void ensureCapacity(size_t personNum)
        {
            inCountryMask.allocate(personNum);
        }

        void reset(size_t personNum)
        {
            if (inCountryMask.data)
                std::fill(inCountryMask.begin(), inCountryMask.begin() + personNum, 0);
            cityBuf.clear();
            personBuf.clear();
        }

        void release()
        {
            inCountryMask.free();
            cityBuf.clear();
            cityBuf.shrink_to_fit();
            personBuf.clear();
            personBuf.shrink_to_fit();
        }
    };

    static inline uint64_t countTrianglesCPUOp(
        const EdgeDatePack &knowsLg,
        const uint8_t *inCountry,
        VID src_begin,
        VID src_end,
        Date startDate,
        Date endDate)
    {
        using std::lower_bound;

        auto perEdgeCounts = CPU::TraversalEdges(
            knowsLg,
            static_cast<uint32_t>(src_begin),
            static_cast<uint32_t>(src_end),
            [&](VID src)
            {
                return inCountry[src] != 0;
            },
            [&](VID dst)
            {
                return inCountry[dst] != 0;
            },
            // Process: for each (p1, p2) inside the country, count all p3
            // such that p1 -> p2 -> p3 and p1 -> p3 exist and all three edges are in date range
            [&](VID p1, VID p2) -> uint64_t
            {
                if (!inCountry[p1] || !inCountry[p2])
                    return 0ull;

                // Get adjacency ranges for p1 and p2
                auto r1 = CPU::GetRangeFromIndex(knowsLg, p1);
                auto r2 = CPU::GetRangeFromIndex(knowsLg, p2);

                // Locate index of edge (p1, p2) inside p1's adjacency
                auto it12 = lower_bound(
                    knowsLg.value.begin() + r1.first,
                    knowsLg.value.begin() + r1.second,
                    p2);

                if (it12 == knowsLg.value.begin() + r1.second || *it12 != p2)
                    return 0ull;

                VID e12 = static_cast<VID>(it12 - knowsLg.value.begin());
                Date d12 = knowsLg.creationDate[e12];
                if (d12 < startDate || d12 > endDate)
                    return 0ull;

                uint64_t localCount = 0;

                // Second hop: p2 -> p3
                for (VID e2 = r2.first; e2 < r2.second; ++e2)
                {
                    VID p3 = knowsLg.value[e2];
                    if (!inCountry[p3])
                        continue;

                    Date d23 = knowsLg.creationDate[e2];
                    if (d23 < startDate || d23 > endDate)
                        continue;

                    // Check existence of edge (p1, p3) in p1's neighbors
                    auto it13 = lower_bound(
                        knowsLg.value.begin() + (e12 + 1),
                        knowsLg.value.begin() + r1.second,
                        p3);

                    if (it13 == knowsLg.value.begin() + r1.second || *it13 != p3)
                        continue;

                    VID e13 = static_cast<VID>(it13 - knowsLg.value.begin());
                    Date d13 = knowsLg.creationDate[e13];
                    if (d13 < startDate || d13 > endDate)
                        continue;

                    ++localCount;
                }

                return localCount;
            },
            knowsLg.value.size());

        // Global sum of per-edge triangle counts
        uint64_t total = 0;
        for (auto c : perEdgeCounts)
            total += c;
        return total;
    }

    static inline uint64_t countTrianglesGPUOp(
        const GPUPipelineContext &gpuStage,
        GPUReusableBuffers &gpuBuf,
        const uint8_t *hostMask,
        uint32_t personNum,
        VID src_begin,
        VID src_end,
        Date startDate,
        Date endDate,
        cudaStream_t stream)
    {
        using VertexIdType = VID;

        uint32_t src_num = static_cast<uint32_t>(src_end - src_begin);
        if (src_num == 0)
            return 0;

        gpuBuf.ensureCapacity(personNum, stream);
        gpuBuf.resetCounter(stream);

        cudaMemcpyAsync(gpuBuf.inCountryMask.data,
                        hostMask,
                        static_cast<size_t>(personNum) * sizeof(uint8_t),
                        cudaMemcpyHostToDevice,
                        stream);

        auto *d_offsets = gpuStage.knows.offsets.data;
        auto *d_dst = gpuStage.knows.dst.data;
        auto *d_dates_ptr = gpuStage.creationDate.data;
        auto *d_mask_ptr = gpuBuf.inCountryMask.data;
        auto *d_count = gpuBuf.triangleCount.data;

        // Source filter: local_id is [0, src_num)
        auto srcFilter = [src_begin, d_mask_ptr] __device__(uint32_t local_id)
        {
            VertexIdType p1 = static_cast<VertexIdType>(src_begin + local_id);
            return d_mask_ptr[p1] != 0;
        };

        // Destination filter: only persons in the country
        auto dstFilter = [d_mask_ptr] __device__(VertexIdType dst)
        {
            return d_mask_ptr[dst] != 0;
        };

        // Process: for each (p1, p2) edge, count all triangles (p1, p2, p3)
        // with p1 < p2 < p3 (enforced by search range) and all edges within [startDate, endDate],
        // and add to d_count via atomicAdd
        auto process = [src_begin,
                        d_offsets,
                        d_dst,
                        d_dates_ptr,
                        d_mask_ptr,
                        startDate,
                        endDate,
                        d_count] __device__(uint32_t local_id, VertexIdType p2)
        {
            VertexIdType p1 = static_cast<VertexIdType>(src_begin + local_id);
            if (!d_mask_ptr[p1] || !d_mask_ptr[p2])
                return;

            // Neighbor range of p1: [p1_begin, p1_end)
            uint32_t p1_begin = d_offsets[p1];
            uint32_t p1_end = d_offsets[p1 + 1];

            // Find index of edge (p1, p2) to read its date
            uint32_t idx12 = 0;
            if (!binarySearchIdx(idx12,
                                 static_cast<uint32_t>(p2),
                                 reinterpret_cast<uint32_t *>(d_dst),
                                 p1_begin, p1_end))
                return;

            Date d12 = d_dates_ptr[idx12];
            if (d12 < startDate || d12 > endDate)
                return;

            // Neighbor range of p2: [p2_begin, p2_end)
            uint32_t p2_begin = d_offsets[p2];
            uint32_t p2_end = d_offsets[p2 + 1];

            // Second hop: p2 -> p3
            for (uint32_t e2 = p2_begin; e2 < p2_end; ++e2)
            {
                VertexIdType p3 = d_dst[e2];
                if (!d_mask_ptr[p3])
                    continue;

                Date d23 = d_dates_ptr[e2];
                if (d23 < startDate || d23 > endDate)
                    continue;

                // Check edge (p1, p3) in p1's adjacency
                uint32_t idx13 = 0;
                if (!binarySearchIdx(idx13,
                                     static_cast<uint32_t>(p3),
                                     reinterpret_cast<uint32_t *>(d_dst),
                                     idx12 + 1, p1_end))
                    continue;

                Date d13 = d_dates_ptr[idx13];
                if (d13 < startDate || d13 > endDate)
                    continue;

                atomicAddUint64(d_count, 1ull);
            }
        };

        GPU::TraversalEdges<VertexIdType>(
            gpuStage.knows,
            static_cast<uint32_t>(src_begin),
            src_num,
            0,
            gpuStage.knows.numEdges(),
            srcFilter,
            dstFilter,
            process,
            stream);

        uint64_t host_count = 0;
        cudaMemcpyAsync(&host_count, d_count, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        return host_count;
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

        auto &knowsLg = graph.knowsLg;
        auto &personNum = graph.personNum;
        size_t graphInputBytes =
            knowsLg.offset.size() * sizeof(uint32_t) +
            knowsLg.value.size() * sizeof(VID) +
            knowsLg.creationDate.size() * sizeof(Date) +
            static_cast<size_t>(personNum) * sizeof(uint8_t);

        if (cfg.pool_optimization)
        {
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(graphInputBytes, graphInputBytes);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<GPU::StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;
        runtime.hostBuf.ensureCapacity(personNum);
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
        runtime.hostBuf.release();
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &placeMap = graph.placeMap;
        auto &cntyCity = graph.cntyCity;
        auto &cityPerson = graph.cityPerson;

        auto &personNum = graph.personNum;
        auto &knowsLg = graph.knowsLg;

        bool range_view = cfg.range_view;
        double comp_time_start = timestamp();
        double mem_time = 0.0;
        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            auto &param = params[pi];
            auto cn_vid = placeMap.at(param.country);
            auto startDate = param.startDate;
            auto endDate = param.endDate;

            hostBuf.reset(personNum);

            VID start_person = 0;
            VID end_person = 0;
            bool hasPersonInCountry = false;

            if (range_view)
            {
                auto cityRange = CPU::GetRangeFromIndex(cntyCity, cn_vid);
                auto personRange = CPU::GetCustomRangeFromIndex(
                    cityPerson, cityRange.first, cityRange.second);

                start_person = personRange.first;
                end_person = personRange.second;

                if (start_person < end_person)
                {
                    hasPersonInCountry = true;
                    std::fill(hostBuf.inCountryMask.begin() + start_person,
                              hostBuf.inCountryMask.begin() + end_person,
                              static_cast<uint8_t>(1));
                }
            }
            else
            {
                start_person = 0;
                end_person = personNum;

                graph.cntyCityNaive.getValue(cn_vid, hostBuf.cityBuf);
                for (VID cityVid : hostBuf.cityBuf)
                {
                    graph.cityPersonNaive.getValue(cityVid, hostBuf.personBuf);
                    for (VID personVid : hostBuf.personBuf)
                    {
                        hostBuf.inCountryMask[personVid] = 1;
                        hasPersonInCountry = true;
                    }
                    hostBuf.personBuf.clear();
                }
                hostBuf.cityBuf.clear();
            }

            if (!hasPersonInCountry)
            {
                printParam(pi, param);
                std::vector<Result> empty;
                printResults(empty);
                continue;
            }

            std::vector<OperationType> plan = {
                OperationType::Traversal};

            std::vector<ScheduleInfo> infos(plan.size());
            auto dataSize0 = static_cast<size_t>(personNum) * sizeof(uint8_t);
            infos[0] = ScheduleInfo(gpuStage.stagedBytes + dataSize0 + sizeof(uint64_t),
                                    OperationType::Traversal, DataComplexity::Simple);
            infos[0].src = static_cast<size_t>(end_person - start_person);
            infos[0].edges = static_cast<size_t>(knowsLg.value.size());
            infos[0].atomic_process = true;
            attachStagingProbe(infos[0], gpuStage.staging, dataSize0,
                               static_cast<double>(cfg.copy_speed), defaultStream);

            DynamicScheduler dynSched(scheduler, plan, infos, {});
            auto s_trav_agg = dynSched.decideNext();

            uint64_t triangleCount = 0;
            if (s_trav_agg.backend == Backend::GPU)
            {
                if (s_trav_agg.waitBeforeExecute && s_trav_agg.waitFn)
                    s_trav_agg.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                triangleCount = countTrianglesGPUOp(
                    gpuStage,
                    gpuBuf,
                    hostBuf.inCountryMask.data,
                    personNum,
                    start_person,
                    end_person,
                    startDate,
                    endDate,
                    defaultStream);
            }
            else
            {
                triangleCount = countTrianglesCPUOp(
                    knowsLg,
                    hostBuf.inCountryMask.data,
                    start_person,
                    end_person,
                    startDate,
                    endDate);
            }

            dynSched.commit(s_trav_agg, sizeof(uint64_t));

            std::vector<Result> results;
            results.emplace_back(Result{triangleCount});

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
} // namespace BI11
