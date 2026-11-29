#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI15
{
    using namespace BI;

    // Param - person1Id:ID|person2Id:ID|startDate:DATE|endDate:DATE
    struct Param
    {
        ID person1Id;
        ID person2Id;
        Date startDate;
        Date endDate;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-15" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID person1Id = stoID(fields[0]);
            ID person2Id = stoID(fields[1]);
            Date startDate = stoDate(fields[2]);
            Date endDate = stoDate(fields[3]);
            params.emplace_back(Param{person1Id, person2Id, startDate, endDate});
            return true;
        };
        if (!BI::readCSVFile(filename, processLine, 4))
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
        printf("%d-Parameter: %lu %lu %s %s\n", pi, param.person1Id, param.person2Id, formatDate(param.startDate).c_str(), formatDate(param.endDate).c_str());
    }
}

/* Main function */
namespace BI15
{
    static const int MAX_WEIGHT = 8;

    struct Result
    {
        float weight;
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%.5f\n", result.weight);
        }
        printf("\n");
    }

    /* BI15: Trusted connection paths through forums created in a given timeframe
     * description:
     * Given two Persons with IDs $person1Id and $person2Id,
     * calculate the cost of the weighted shortest path between these two Persons,
     * in the subgraph induced by the knows relationship.
     * The interaction score of a knows edge is calculated based on the interactions of its Person endpoints:
     *   • Every direct reply (by one of the Persons) to a Post (by the other Person) is 1.0 point.
     *   • Every direct reply (by one of the Persons) to a Comment (by the other Person) is 0.5 points.
     *
     * Only consider Messages that were created in a Forum that was created
     * within the timeframe (interval) [$startDate, $endDate].
     * Note that for Comments, the containing Forum is that of the Post that the comment (transitively) replies to.
     * Also note that interactions are counted both ways.
     * The weight for the shortest path algorithm is determined as 1/(interaction score+1).
     *
     * The result of the query is a single number, the cost of the weighted shortest path.
     * If no such path exists, the query should return −1.0.
     */

}

namespace BI15
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // EdgeScoreMap
    //  { map: vid -> idx of offset,
    //   offset: range[off[idx], off[idx+1]),
    //   value: PersonVid, score }
    typedef struct EdgeScoreMap : public BI::EdgeMap
    {
        std::vector<uint32_t> score;
        // Member function to add a key-value pair with score
        void addMap(const BI::VID &key, const BI::VIDVec &value, const std::vector<uint32_t> &score)
        {
            BI::EdgeMap::addMap(key, value);
            this->score.insert(this->score.end(), score.begin(), score.end());
        }
    } EdgeScoreMap;

    typedef struct EdgeScore
    {
        BI::VID neighbor;
        uint32_t score;
    } EdgeScore;

    using ScoreMap = std::unordered_map<BI::VID, std::vector<EdgeScore>>;

    void addEdgeScore(ScoreMap &scoreMap, BI::VID person1, BI::VID person2, uint32_t score)
    {
        auto min_person = std::min(person1, person2);
        auto max_person = std::max(person1, person2);
        // if the edge already exists, add the score to the existing score
        if (scoreMap.find(min_person) != scoreMap.end())
        {
            auto it = std::find_if(scoreMap[min_person].begin(), scoreMap[min_person].end(), [max_person](const EdgeScore &es)
                                   { return es.neighbor == max_person; });
            if (it != scoreMap[min_person].end())
            {
                it->score = it->score + score;
                return;
            }
        }
        // otherwise, add a new entry
        scoreMap[min_person].emplace_back(EdgeScore{max_person, score});
    }

    uint32_t findEdgeScoreMap(EdgeScoreMap &scoreMap, BI::VID person1, BI::VID person2)
    {
        auto min_person = std::min(person1, person2);
        auto max_person = std::max(person1, person2);
        BI::VID idx;
        if (scoreMap.getMapValue(min_person, idx))
        {
            auto neighbors_start = scoreMap.offset[idx];
            auto neighbors_end = scoreMap.offset[idx + 1];
            for (auto neighbor_i = neighbors_start; neighbor_i < neighbors_end; neighbor_i++)
            {
                auto neighbor = scoreMap.value[neighbor_i];
                if (neighbor == max_person)
                {
                    return scoreMap.score[neighbor_i];
                }
            }
        }
        return 0;
    }

    // EdgeScoreMapCUDA
    // { idx_plus_one: vid -> idx of offset + 1,
    //   offset: [off[idx_plus_one], off[idx_plus_one+1]),
    //   value: vid
    //   score }
    // Usage: idx = idx_plus_one[vid], start = offset[idx], end = offset[idx+1], vid = value[start, end)
    // Note: copyFromEdgeMapWithLeadingZero will add leading 0 to offset,
    //       which is useful for visiting in CUDA kernel.
    typedef struct EdgeScoreMapCUDA : public BI::EdgeMapCUDA
    {
        uint32_t *score;

        void copyFromHost(EdgeScoreMap &hostMap, uint32_t num)
        {
            copyFromEdgeMapWithLeadingZero(hostMap, num);
            cudaMalloc((void **)&score, hostMap.score.size() * sizeof(uint32_t));
            cudaMemcpy(score, hostMap.score.data(), hostMap.score.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }

        void free(cudaStream_t stream = 0)
        {
            BI::EdgeMapCUDA::free(stream);
            cudaFreeAsync(score, stream);
            score = nullptr;
        }
    } EdgeScoreMapCUDA;

    __device__ uint32_t findEdgeScore(EdgeScoreMapCUDA edgeScoreMap, BI::VID person1, BI::VID person2)
    {
        auto min = person1 < person2 ? person1 : person2;
        auto max = person1 > person2 ? person1 : person2;
        auto edge_idx = edgeScoreMap.idx_plus_one[min];
        if (edge_idx > 0)
        {
            auto edge_start = edgeScoreMap.offset[edge_idx];
            auto edge_end = edgeScoreMap.offset[edge_idx + 1];
            for (auto i = edge_start; i < edge_end; i++)
            {
                if (edgeScoreMap.value[i] == max)
                {
                    return edgeScoreMap.score[i];
                }
            }
        }
        return 0;
    }

    // One relaxation candidate for an edge (u -> v)
    struct RelaxEdgeCandidate
    {
        VID dst;
        float newDist;
    };

    // Aggregated relaxation for a vertex (min distance over all incoming candidates)
    struct RelaxUpdate
    {
        VID dst;
        float bestDist;
    };

    inline size_t countRangeNumEdges(const RangeNumMap &rangeMap)
    {
        size_t total = 0;
        for (auto n : rangeMap.num)
        {
            total += static_cast<size_t>(n);
        }
        return total;
    }

    struct GPUPipelineContext
    {
        GLAP::GPU::DeviceEdgeCSR<VID> knowsLg;
        GLAP::GPU::DeviceEdgeCSR<VID> knowsSm;
        GLAP::GPU::StagingHandle staging;
        size_t stagedBytes = 0;
        VID personNum = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            personNum = graph.personNum;

            stagedBytes = (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
                          (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID);

            staging.begin(stageStream, stagedBytes);

            knowsLg.copyFromHost(graph.knowsLg.offset, graph.knowsLg.value, stageStream);
            knowsSm.copyFromHost(graph.knowsSm.offset, graph.knowsSm.value, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            knowsLg.free(stream);
            knowsSm.free(stream);
            staging.release(stream);
            stagedBytes = 0;
            personNum = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<float> distances;
        DeviceVector<uint8_t> active;
        DeviceVector<uint8_t> nextActive;
        DeviceArray<uint32_t> relaxCounter;
        PinnedHostBuffer<uint32_t> hostCounter;
        PinnedHostBuffer<uint64_t> hostActiveCount;
        DeviceVector<RelaxEdgeCandidate> relaxCandidates;
        DeviceVector<RelaxEdgeCandidate> filteredCandidates;
        DeviceVector<RelaxUpdate> relaxUpdates;
        DeviceVector<uint8_t> updateMarks;

        void ensureCapacity(VID personCap, size_t edgeCap, cudaStream_t stream)
        {
            distances.resize(personCap, stream);
            active.resize(personCap, stream);
            nextActive.resize(personCap, stream);

            if (relaxCounter.data == nullptr)
                relaxCounter.allocate(1, stream);
            if (hostCounter.data == nullptr)
                hostCounter.allocate(1);
            if (hostActiveCount.data == nullptr)
                hostActiveCount.allocate(1);

            relaxCandidates.resize(static_cast<uint32_t>(edgeCap), stream);
            filteredCandidates.resize(static_cast<uint32_t>(edgeCap), stream);
            relaxUpdates.resize(static_cast<uint32_t>(personCap), stream);
            updateMarks.resize(static_cast<uint32_t>(personCap), stream);
        }

        void release(cudaStream_t stream = 0)
        {
            distances.free(stream);
            active.free(stream);
            nextActive.free(stream);
            relaxCounter.free(stream);
            hostCounter.free();
            hostActiveCount.free();
            relaxCandidates.free(stream);
            filteredCandidates.free(stream);
            relaxUpdates.free(stream);
            updateMarks.free(stream);
        }
    };

    struct HostReusableBuffers
    {
        std::vector<uint8_t> postMask;
        std::vector<uint8_t> cmtMask;

        void ensureCapacity(size_t postCap, size_t cmtCap, size_t scoreCap)
        {
            postMask.assign(postCap, 0);
            cmtMask.assign(cmtCap, 0);
        }

        void resetMasks()
        {
            std::fill(postMask.begin(), postMask.end(), 0);
            std::fill(cmtMask.begin(), cmtMask.end(), 0);
        }
    };

    // CPU Bellman-Ford shortest path
    inline bool shortestPathWeightCPU_Op(EdgeScoreMap &edgeScoreMap, VID start, VID target, float &weight, BI::Graph &graph)
    {
        using namespace GLAP::CPU;
        using namespace BI;

        const VID totalVertices = graph.personNum;
        const float INF = static_cast<float>(MAX_WEIGHT);

        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        std::vector<float> distances(totalVertices, INF);
        std::vector<uint8_t> active(totalVertices, 0);
        std::vector<uint8_t> nextActive(totalVertices, 0);

        distances[start] = 0.0f;
        active[start] = 1;

        auto relaxFromOneEdgePack = [&](const EdgePack &knows,
                                        std::vector<RelaxEdgeCandidate> &out)
        {
            auto local = TraversalEdges(
                knows,
                0, totalVertices,
                // sourceFilter: only active vertices with finite distance
                [&](VID src)
                {
                    return active[src] != 0 && distances[src] < INF;
                },
                [&](VID)
                {
                    return true;
                },
                // process: compute candidate relaxation
                [&](VID src, VID dst) -> RelaxEdgeCandidate
                {
                    uint32_t score = findEdgeScoreMap(edgeScoreMap, src, dst);
                    float w = 2.0f / (static_cast<float>(score) + 2.0f);
                    float nd = distances[src] + w;
                    return RelaxEdgeCandidate{dst, nd};
                },
                knows.value.size());

            out.insert(out.end(), local.begin(), local.end());
        };

        for (VID iter = 0; iter < totalVertices - 1; ++iter)
        {
            std::vector<RelaxEdgeCandidate> candidates;
            candidates.reserve(static_cast<size_t>(knowsLg.value.size() + knowsSm.value.size()) / 8 + 1);

            // 1-hop relaxations from current frontier
            relaxFromOneEdgePack(knowsLg, candidates);
            relaxFromOneEdgePack(knowsSm, candidates);

            if (candidates.empty())
                break;

            // Drop candidates that don’t improve current distance
            candidates = Filter<RelaxEdgeCandidate>(
                candidates,
                [&](const RelaxEdgeCandidate &c)
                {
                    return c.newDist + 1e-6f < distances[c.dst];
                });

            if (candidates.empty())
                break;

            // Group by destination vertex
            auto grouped = GroupBy<VID, RelaxEdgeCandidate, VIDHash>(
                candidates,
                [](const RelaxEdgeCandidate &c)
                {
                    return c.dst;
                });

            // Aggregate: for each dst, take min newDist
            auto updates = Aggregate<decltype(grouped), RelaxUpdate>(
                grouped,
                [&](const VID &dst,
                    const std::vector<RelaxEdgeCandidate> &bucket) -> RelaxUpdate
                {
                    float best = distances[dst];
                    for (const auto &c : bucket)
                    {
                        if (c.newDist < best)
                            best = c.newDist;
                    }
                    return RelaxUpdate{dst, best};
                });

            std::fill(nextActive.begin(), nextActive.end(), 0);
            bool anyUpdated = false;

            for (const auto &u : updates)
            {
                if (u.bestDist + 1e-6f < distances[u.dst])
                {
                    distances[u.dst] = u.bestDist;
                    nextActive[u.dst] = 1;
                    anyUpdated = true;
                }
            }

            if (!anyUpdated)
                break;

            active.swap(nextActive);
        }

        if (distances[target] >= INF)
            return false;

        weight = distances[target];
        return true;
    }

    inline bool shortestPathWeightGPU_Op(const GPUPipelineContext &ctx,
                                         GPUReusableBuffers &buf,
                                         const EdgeScoreMap &edgeScoreMap,
                                         VID start,
                                         VID target,
                                         float &weight,
                                         cudaStream_t stream)
    {
        using namespace GLAP::GPU;
        const VID totalVertices = ctx.personNum;
        const float INF = static_cast<float>(MAX_WEIGHT);

        if (totalVertices == 0)
            return false;

        EdgeScoreMap edgeScoreCopy = edgeScoreMap;
        EdgeScoreMapCUDA d_edgeScoreMap;
        d_edgeScoreMap.copyFromHost(edgeScoreCopy, totalVertices);

        Projection<float>(
            totalVertices,
            makeSelector([INF] __device__(uint32_t)
                         { return INF; }),
            buf.distances,
            stream);

        cudaMemsetAsync(buf.active.data, 0, static_cast<size_t>(totalVertices) * sizeof(uint8_t), stream);
        cudaMemsetAsync(buf.nextActive.data, 0, static_cast<size_t>(totalVertices) * sizeof(uint8_t), stream);

        const uint8_t one = 1;
        const float zero = 0.0f;
        cudaMemcpyAsync(buf.active.data + start, &one, sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(buf.distances.data + start, &zero, sizeof(float), cudaMemcpyHostToDevice, stream);

        for (VID iter = 0; iter < totalVertices - 1; ++iter)
        {
            cudaMemsetAsync(buf.relaxCounter.data, 0, sizeof(uint32_t), stream);
            cudaMemsetAsync(buf.nextActive.data, 0, static_cast<size_t>(totalVertices) * sizeof(uint8_t), stream);

            auto srcFilter = [activePtr = buf.active.data] __device__(uint32_t local_id)
            {
                return activePtr[local_id] != 0;
            };

            NullFilter dstFilter;

            auto process = [distPtr = buf.distances.data,
                            counter = buf.relaxCounter.data,
                            out = buf.relaxCandidates.data,
                            edgeScoreDev = d_edgeScoreMap] __device__(uint32_t local_id, VID dst)
            {
                const VID src = local_id;
                const float currentDist = distPtr[src];
                if (currentDist >= static_cast<float>(MAX_WEIGHT))
                    return;

                uint32_t score = findEdgeScore(edgeScoreDev, src, dst);
                float w = 2.0f / (static_cast<float>(score) + 2.0f);
                float newDist = currentDist + w;

                uint32_t idx = atomicAdd(counter, 1u);
                out[idx] = RelaxEdgeCandidate{dst, newDist};
            };

            TraversalEdges<VID>(ctx.knowsLg, 0, totalVertices, 0, ctx.knowsLg.numEdges(),
                                srcFilter, dstFilter, process, stream);

            TraversalEdges<VID>(ctx.knowsSm, 0, totalVertices, 0, ctx.knowsSm.numEdges(),
                                srcFilter, dstFilter, process, stream);

            buf.relaxCandidates.setsize(buf.relaxCounter.data, stream);
            cudaMemcpyAsync(buf.hostCounter.data, buf.relaxCounter.data, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            uint32_t candidateCount = buf.hostCounter.data[0];
            if (candidateCount == 0)
                break;

            auto pred = [distPtr = buf.distances.data] __device__(const RelaxEdgeCandidate &c)
            { return c.newDist + 1e-6f < distPtr[c.dst]; };

            GPU::Filter(
                buf.relaxCandidates,
                pred,
                buf.filteredCandidates,
                stream);

            cudaStreamSynchronize(stream);
            if (buf.filteredCandidates.size() == 0)
                break;

            auto groups = GroupBy<VID, RelaxEdgeCandidate>(
                buf.filteredCandidates,
                makeSelector([] __device__(const RelaxEdgeCandidate &c)
                             { return c.dst; }),
                stream);

            buf.relaxUpdates.free(stream);
            buf.relaxUpdates = Aggregate<VID, RelaxEdgeCandidate, RelaxUpdate>(
                groups,
                makeAggregator([] __device__(const VID &dst, const RelaxEdgeCandidate *vals, uint32_t size)
                               {
                                   float best = vals[0].newDist;
                                   for (uint32_t i = 1; i < size; ++i)
                                       if (vals[i].newDist < best)
                                           best = vals[i].newDist;
                                   return RelaxUpdate{dst, best}; }),
                stream);

            groups.free(stream);

            Projection<uint8_t>(
                buf.relaxUpdates.size(),
                makeSelector([updates = buf.relaxUpdates.data,
                              distPtr = buf.distances.data,
                              nextPtr = buf.nextActive.data] __device__(uint32_t idx)
                             {
                                 const auto &u = updates[idx];
                                 distPtr[u.dst] = u.bestDist;
                                 nextPtr[u.dst] = 1;
                                 return static_cast<uint8_t>(1); }),
                buf.updateMarks,
                stream);

            buf.hostActiveCount[0] = 0;
            Aggregate(buf.nextActive, makePredicate([] __device__(uint8_t v)
                                                    { return v != 0; }),
                      buf.hostActiveCount.data, stream);
            cudaStreamSynchronize(stream);
            if (buf.hostActiveCount[0] == 0)
                break;

            cudaMemcpyAsync(buf.active.data, buf.nextActive.data,
                            static_cast<size_t>(totalVertices) * sizeof(uint8_t),
                            cudaMemcpyDeviceToDevice, stream);
        }

        float targetDist = 0.0f;
        cudaMemcpyAsync(&targetDist, buf.distances.data + target, sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        d_edgeScoreMap.free(stream);

        if (targetDist >= INF)
            return false;

        weight = targetDist;
        return true;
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

        const VID postCap = graph.postNum;
        const VID cmtCap = graph.commentNum;
        const VID personCap = graph.personNum;
        const size_t interactionCap = countRangeNumEdges(graph.postCmt) + countRangeNumEdges(graph.cmtSubCmt);
        const size_t knowsEdgeCap = graph.knowsLg.value.size() + graph.knowsSm.value.size();

        size_t graphInputBytes =
            (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
            (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID);

        if (cfg.pool_optimization)
        {
            size_t peakBytes = graphInputBytes +
                               interactionCap * sizeof(EdgeScore) +
                               knowsEdgeCap * (sizeof(RelaxEdgeCandidate) + sizeof(RelaxUpdate));
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(peakBytes, graphInputBytes);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<GPU::StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;
        runtime.gpuStage.launch(graph, stageStream);
        runtime.gpuBuf.ensureCapacity(personCap, knowsEdgeCap, defaultStream);
        runtime.hostBuf.ensureCapacity(postCap, cmtCap, interactionCap);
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
        using namespace GLAP;
        using namespace GLAP::CPU;
        using namespace GLAP::GPU;
        using namespace GLAP::Hybrid;
        using namespace BI;

        const VID postCap = graph.postNum;
        const VID cmtCap = graph.commentNum;
        const VID personCap = graph.personNum;
        const size_t interactionCap = countRangeNumEdges(graph.postCmt) + countRangeNumEdges(graph.cmtSubCmt);
        const size_t knowsEdgeCap = graph.knowsLg.value.size() + graph.knowsSm.value.size();

        size_t graphInputBytes =
            (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
            (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID);

        bool range_view = cfg.range_view;
        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const VID per_vid1 = graph.personID2VID.at(param.person1Id);
            const VID per_vid2 = graph.personID2VID.at(param.person2Id);
            const DateTime startDate = param.startDate;
            const DateTime endDate = param.endDate;

            hostBuf.resetMasks();

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::Traversal,
                OperationType::Filter,
                OperationType::GroupBy,
                OperationType::Aggregate};

            std::vector<ScheduleInfo> infos(plan.size());

            size_t scoreBytes = interactionCap * sizeof(EdgeScore);
            size_t pathBytes = personCap * (sizeof(float) + 2 * sizeof(uint8_t)) + knowsEdgeCap * sizeof(RelaxEdgeCandidate);

            infos[0] = ScheduleInfo(graphInputBytes + scoreBytes, OperationType::Traversal, DataComplexity::Complex);

            const size_t knows_lg_edges = static_cast<size_t>(graph.knowsLg.value.size());
            const size_t knows_sm_edges = static_cast<size_t>(graph.knowsSm.value.size());
            const size_t knows_edges = knows_lg_edges > knows_sm_edges ? knows_lg_edges : knows_sm_edges;
            infos[1].src = static_cast<size_t>(personCap);
            infos[1].edges = knows_edges;
            infos[1].atomic_process = true;

            // infos[1] = ScheduleInfo(graphInputBytes + pathBytes, OperationType::Traversal, DataComplexity::Simple);
            attachStagingProbe(infos[1], gpuStage.staging, pathBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec path{{1, 2, 3, 4}, graphInputBytes + pathBytes, DataComplexity::Simple};

            DynamicScheduler dynSched(scheduler, plan, infos, {path});

            // Step 0: build interaction scores on CPU (complex, map-heavy)
            auto s_collect = dynSched.decideNext();

            ScoreMap scoreMap;

            if (range_view)
            {
                CPU::TraversalRange(
                    graph.forumPost,
                    0, static_cast<uint32_t>(graph.forumNum),
                    [&](uint32_t forumVid, uint32_t postBegin, uint32_t postEnd)
                    {
                        // Filter forums by creationDate in [startDate, endDate]
                        auto ts = graph.forum.creationDate[forumVid];
                        if (ts < startDate || ts > endDate)
                            return 0;

                        std::fill(hostBuf.postMask.begin() + postBegin, hostBuf.postMask.begin() + postEnd, 1);

                        for (VID post = postBegin; post < postEnd; ++post)
                        {
                            VID idx;
                            if (graph.postCmt.getMapValue(post, idx))
                            {
                                auto cmtStart = graph.postCmt.offset[idx];
                                auto cmtEnd = graph.postCmt.offset[idx + 1];
                                std::fill(hostBuf.cmtMask.begin() + cmtStart, hostBuf.cmtMask.begin() + cmtEnd, 1);
                            }
                        }
                        return 0;
                    });
            }
            else
            {
                CPU::TraversalEdges(
                    graph.forumPostNaive,
                    0, graph.forumNum,
                    NullFilter{}, NullFilter{},
                    [&](VID forum, VID post)
                    {
                        // Filter forums by creationDate in [startDate, endDate]
                        auto ts = graph.forum.creationDate[forum];
                        if (ts < startDate || ts > endDate)
                            return 0;

                        hostBuf.postMask[post] = 1;

                        VID idx;
                        if (graph.postCmt.getMapValue(post, idx))
                        {
                            auto cmtStart = graph.postCmt.offset[idx];
                            auto cmtEnd = graph.postCmt.offset[idx + 1];
                            for (VID cmt = cmtStart; cmt < cmtEnd; ++cmt)
                            {
                                hostBuf.cmtMask[cmt] = 1;
                            }
                        }
                        return 0;
                    },
                    graph.forumPostNaive.value.size());
            }

            // case 1: post <- direct comment
            for (VID post = 0; post < postCap; ++post)
            {
                if (!hostBuf.postMask[post])
                    continue;
                VID idx;
                if (graph.postCmt.getMapValue(post, idx))
                {
                    auto cmtStart = graph.postCmt.offset[idx];
                    auto cmtEnd = cmtStart + graph.postCmt.num[idx];
                    for (VID cmt = cmtStart; cmt < cmtEnd; ++cmt)
                    {
                        addEdgeScore(scoreMap, graph.cmtCreator[cmt], graph.postCreator[post], 2);
                    }
                }
            }

            // case 2: comment <- direct sub-comment
            for (VID cmt = 0; cmt < cmtCap; ++cmt)
            {
                if (!hostBuf.cmtMask[cmt])
                    continue;
                VID idx;
                if (graph.cmtSubCmt.getMapValue(cmt, idx))
                {
                    auto subStart = graph.cmtSubCmt.offset[idx + 1];
                    auto subEnd = subStart + graph.cmtSubCmt.num[idx];
                    for (VID sub = subStart; sub < subEnd; ++sub)
                    {
                        addEdgeScore(scoreMap, graph.cmtCreator[sub], graph.cmtCreator[cmt], 1);
                    }
                }
            }

            // Convert ScoreMap -> EdgeScoreMap (CSR-like)
            EdgeScoreMap edgeScoreMap;
            for (VID person = 0; person < graph.personNum; ++person)
            {
                std::vector<EdgeScore> edges;
                if (getHashMapValue(scoreMap, person, edges))
                {
                    VIDVec neighbors;
                    std::vector<uint32_t> scores;
                    neighbors.reserve(edges.size());
                    scores.reserve(edges.size());
                    for (auto &edge : edges)
                    {
                        neighbors.emplace_back(edge.neighbor);
                        scores.emplace_back(edge.score);
                    }
                    edgeScoreMap.addMap(person, neighbors, scores);
                }
            }

            dynSched.commit(s_collect, scoreMap.size() * (sizeof(VID) + sizeof(EdgeScore)));

            // Step 1: shortest path (CPU or GPU)
            auto s_path = dynSched.decideNext();

            float weight = 0.0f;
            bool reachable = false;

            if (s_path.backend == Backend::GPU)
            {
                if (s_path.waitBeforeExecute && s_path.waitFn)
                    s_path.waitFn();
                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                reachable = shortestPathWeightGPU_Op(gpuStage, gpuBuf, edgeScoreMap, per_vid1, per_vid2, weight, defaultStream);
            }
            else
            {
                reachable = shortestPathWeightCPU_Op(edgeScoreMap, per_vid1, per_vid2, weight, graph);
            }

            dynSched.commit(s_path, pathBytes);

            std::vector<Result> results;
            if (reachable)
                results.emplace_back(Result{weight});
            else
                results.emplace_back(Result{-1.0f});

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
} // namespace BI15
