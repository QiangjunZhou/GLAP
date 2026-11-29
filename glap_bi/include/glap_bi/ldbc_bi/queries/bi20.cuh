#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI20
{
    using namespace BI;

    // Param - company:STRING|person2Id:ID
    struct Param
    {
        LongString company;
        ID person2Id;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-20" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString company = fields[0];
            ID person2Id = stoID(fields[1]);
            params.emplace_back(Param{company, person2Id});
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
        printf("%d-Parameter: %s %lu\n", pi, param.company.c_str(), param.person2Id);
    }
}

/* Main function */
namespace BI20
{
    static const int LIMIT = 20;
    static const int MAX_WEIGHT = 100;

    struct Result
    {
        ID person1Id;
        uint32_t totalWeight;

        /* operator< for sorting by
         * totalWeight ↑
         * person1.id ↑
         */
        bool operator<(const Result &other) const
        {
            if (totalWeight != other.totalWeight)
                return totalWeight < other.totalWeight;
            else
                return person1Id < other.person1Id;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu,%u\n", result.person1Id, result.totalWeight);
        }
        printf("\n");
    }

    /* BI20: Recruitment
     * description:
     * Consider knows edges where the endpoint Persons attended the same University and
     * set the weight of the edge to the absolute difference between the year of enrolment plus 1.
     * If the Persons attended multiple universities, we select the smallest (min) value.
     * Formally:  w = min_studyAtA,studyAtB ∣studyAtA.classYear − studyAtB.classYear∣ + 1
     *
     * Given a $company and a Person person2 with ID $person2Id
     * (who is not working and has not worked at $company),
     * find a different Person (person1) who works or at some point worked in $company and
     * is reachable from person2 through people who have studied together through the shortest weighted path.
     *
     * If there are multiple Person person1 nodes with the same shortest path length, return all of them.
     */

}

namespace BI20
{
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;
    using namespace BI;

    // EdgeScoreMap
    // { map: vid -> idx of offset,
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

    // EdgeScoreMapCUDA
    // { idx_plus_one: vid -> idx of offset + 1,
    //   offset: [off[idx_plus_one], off[idx_plus_one+1]),
    //   value: vid
    //   score }
    // Usage: idx = idx_plus_one[vid], start = offset[idx], end = offset[idx+1], vid = value[start, end)
    // Note: copyFromEdgeMapWithLeadingZero will add leading 0 to offset
    typedef struct EdgeScoreMapCUDA : public BI::EdgeMapCUDA
    {
        uint32_t *score = nullptr;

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

    typedef struct EdgeScore
    {
        BI::VID neighbor;
        uint32_t score;
    } EdgeScore;

    using ScoreMap = std::unordered_map<BI::VID, std::vector<EdgeScore>>;

    // Precomputation
    EdgeScoreMap edgeScoreMap;

    void addMinEdgeScore(ScoreMap &scoreMap, BI::VID person1, BI::VID person2, uint32_t score)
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
                it->score = (it->score > score ? it->score : score);
                return;
            }
        }
        // otherwise, add a new entry
        scoreMap[min_person].emplace_back(EdgeScore{max_person, score});
    }

    void precompute(BI::Graph &graph)
    {
        // auto personNum = graph.personNum;
        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        auto univNum = graph.univNum;
        auto &univStudents = graph.univStudents;

        ScoreMap scoreMap;

        for (auto i = 0; i < univNum; i++)
        {
            auto student_start = univStudents.offset[i];
            auto student_end = univStudents.offset[i + 1];
            for (auto p1_i = student_start; p1_i < student_end; p1_i++)
            {
                auto p1_vid = univStudents.value[p1_i];
                uint32_t p1_year = univStudents.valueUint[p1_i];
                auto per2_lg_s = knowsLg.offset[p1_vid];
                auto per2_lg_e = knowsLg.offset[p1_vid + 1];
                auto per2_sm_s = knowsSm.offset[p1_vid];
                auto per2_sm_e = knowsSm.offset[p1_vid + 1];
                for (auto p2_i = p1_i + 1; p2_i < student_end; p2_i++)
                {
                    auto p2_vid = univStudents.value[p2_i];
                    uint32_t p2_year = univStudents.valueUint[p2_i];
                    uint32_t w = 1 + (p1_year > p2_year ? p1_year - p2_year : p2_year - p1_year);
                    if (p2_vid > p1_vid)
                    {
                        auto it = std::find(knowsLg.value.begin() + per2_lg_s, knowsLg.value.begin() + per2_lg_e, p2_vid);
                        if (it != knowsLg.value.begin() + per2_lg_e)
                        {
                            addMinEdgeScore(scoreMap, p1_vid, p2_vid, w);
                        }
                    }
                    else
                    {
                        auto it = std::find(knowsSm.value.begin() + per2_sm_s, knowsSm.value.begin() + per2_sm_e, p2_vid);
                        if (it != knowsSm.value.begin() + per2_sm_e)
                        {
                            addMinEdgeScore(scoreMap, p1_vid, p2_vid, w);
                        }
                    }
                }
            }
        }

        // convert scoreMap to EdgeScoreMap
        for (BI::VID person_vid = 0; person_vid < graph.personNum; person_vid++)
        {
            std::vector<EdgeScore> edges;
            if (getHashMapValue(scoreMap, person_vid, edges))
            {
                BI::VIDVec neighbors;
                std::vector<uint32_t> scores;
                for (auto &edge : edges)
                {
                    if (edge.score > 0)
                    {
                        neighbors.emplace_back(edge.neighbor);
                        scores.emplace_back(edge.score);
                    }
                }
                edgeScoreMap.addMap(person_vid, neighbors, scores);
            }
        }
    }

    // Relaxation candidate for one edge (u -> v)
    struct RelaxEdgeCandidate
    {
        VID dst;
        uint32_t newDist;
    };

    // Aggregated best relaxation update per vertex
    struct RelaxUpdate
    {
        VID dst;
        uint32_t bestDist;
    };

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

    // Function to find the score associated with the edge connecting two persons identified by their VIDs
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

    struct GPUPipelineContext
    {
        GLAP::GPU::DeviceEdgeCSR<VID> knowsLg;
        GLAP::GPU::DeviceEdgeCSR<VID> knowsSm;
        EdgeScoreMapCUDA edgeScoreMap;
        GLAP::GPU::DeviceVector<VID> compWorkersValue;
        GLAP::GPU::StagingHandle staging;
        size_t stagedBytes = 0;
        VID personNum = 0;

        void launch(const Graph &graph, EdgeScoreMap &scoreMap, cudaStream_t stageStream)
        {
            personNum = graph.personNum;

            stagedBytes = (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
                          (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID) +
                          static_cast<size_t>(graph.personNum) * sizeof(VID) +
                          scoreMap.offset.size() * sizeof(uint32_t) +
                          scoreMap.value.size() * sizeof(VID) +
                          scoreMap.score.size() * sizeof(uint32_t) +
                          graph.compWorkers.value.size() * sizeof(VID);

            staging.begin(stageStream, stagedBytes);

            knowsLg.copyFromHost(graph.knowsLg.offset, graph.knowsLg.value, stageStream);
            knowsSm.copyFromHost(graph.knowsSm.offset, graph.knowsSm.value, stageStream);
            edgeScoreMap.copyFromHost(scoreMap, graph.personNum);
            compWorkersValue.copyFromHost(graph.compWorkers.value, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            knowsLg.free(stream);
            knowsSm.free(stream);
            edgeScoreMap.free(stream);
            compWorkersValue.free(stream);
            staging.release(stream);
            stagedBytes = 0;
            personNum = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<uint32_t> distances;
        DeviceVector<uint8_t> active;
        DeviceVector<uint8_t> nextActive;
        DeviceArray<uint32_t> relaxCounter;
        PinnedHostBuffer<uint32_t> hostCounter;
        PinnedHostBuffer<uint64_t> hostActiveCount;
        DeviceVector<RelaxEdgeCandidate> relaxCandidates;
        DeviceVector<RelaxEdgeCandidate> filteredCandidates;
        DeviceVector<RelaxUpdate> relaxUpdates;
        DeviceVector<uint8_t> updateMarks;
        DeviceVector<uint32_t> targetDistances;
        PinnedHostBuffer<uint32_t> hostTargetWeights;

        void ensureCapacity(VID personCap, size_t edgeCap, VID targetCap, cudaStream_t stream)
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
            targetDistances.resize(static_cast<uint32_t>(targetCap), stream);

            if (targetCap == 0)
            {
                hostTargetWeights.free();
            }
            else if (hostTargetWeights.data == nullptr || hostTargetWeights.size() < targetCap)
            {
                hostTargetWeights.allocate(targetCap);
            }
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
            targetDistances.free(stream);
            hostTargetWeights.free();
        }
    };

    struct HostReusableBuffers
    {
        std::vector<uint32_t> distances;
        std::vector<uint8_t> active;
        std::vector<uint8_t> nextActive;
        std::vector<RelaxEdgeCandidate> candidates;
        std::vector<RelaxEdgeCandidate> filteredCandidates;
        std::vector<RelaxUpdate> updates;
        std::vector<uint32_t> weights;

        void ensureCapacity(VID personCap, size_t edgeCap, VID targetCap)
        {
            distances.assign(personCap, std::numeric_limits<uint32_t>::max());
            active.assign(personCap, 0);
            nextActive.assign(personCap, 0);
            candidates.reserve(edgeCap);
            filteredCandidates.reserve(edgeCap);
            updates.reserve(personCap);
            weights.assign(targetCap, MAX_WEIGHT);
        }

        void reset(VID personCap, VID targetCap, uint32_t infVal)
        {
            distances.assign(personCap, infVal);
            std::fill(active.begin(), active.end(), 0);
            std::fill(nextActive.begin(), nextActive.end(), 0);
            candidates.clear();
            filteredCandidates.clear();
            updates.clear();
            weights.assign(targetCap, MAX_WEIGHT);
        }
    };

    inline bool shortestPathWeightBellmanFordBatchCPU_Op(
        EdgeScoreMap &edgeScoreMap,
        HostReusableBuffers &buf,
        uint32_t &minWeight,
        VID start,
        VID targetStart,
        VID targetEnd,
        const BI::EdgePack &compWorkers,
        std::vector<uint32_t> &weights,
        const BI::Graph &graph)
    {
        using namespace GLAP::CPU;
        using namespace BI;

        const VID totalVertices = graph.personNum;
        const uint32_t INF = std::numeric_limits<uint32_t>::max();

        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        buf.reset(totalVertices, static_cast<VID>(targetEnd - targetStart), INF);

        auto &distances = buf.distances;
        auto &active = buf.active;
        auto &nextActive = buf.nextActive;
        auto &candidates = buf.candidates;
        auto &filteredCandidates = buf.filteredCandidates;
        // auto &updates = buf.updates;
        auto &outWeights = buf.weights;

        distances[start] = 0;
        active[start] = 1;

        // Helper: generate relax candidates from one knows edge pack
        auto relaxFromEdgePack = [&](const BI::EdgePack &knows)
        {
            if (knows.value.empty())
                return;

            // Traversal: only from active sources with distance <= minWeight
            auto local = TraversalEdges(
                knows,
                0, totalVertices,
                [&](VID src) // source filter
                {
                    return active[src] != 0 && distances[src] <= minWeight;
                },
                [&](VID) // destination filter (no-op)
                {
                    return true;
                },
                [&](VID src, VID dst) -> RelaxEdgeCandidate // process
                {
                    uint32_t w = findEdgeScoreMap(edgeScoreMap, src, dst);
                    if (w == 0)
                    {
                        // Mark as invalid candidate
                        return RelaxEdgeCandidate{dst, INF};
                    }
                    uint32_t newDist = distances[src] + w;
                    return RelaxEdgeCandidate{dst, newDist};
                },
                knows.value.size());

            candidates.insert(candidates.end(), local.begin(), local.end());
        };

        // Bellman–Ford main loop with frontier-based relaxation
        for (VID iter = 0; iter < totalVertices - 1; ++iter)
        {
            // Stop if there is no active vertex
            auto activeCount = Aggregate<uint8_t>(
                active,
                [](uint8_t flag)
                {
                    return flag != 0;
                });

            if (activeCount == 0)
                break;

            candidates.clear();

            // 1-hop relaxations from current frontier
            relaxFromEdgePack(knowsLg);
            relaxFromEdgePack(knowsSm);

            if (candidates.empty())
                break;

            // Filter: drop invalid, pruned or non-improving candidates
            filteredCandidates = Filter<RelaxEdgeCandidate>(
                candidates,
                [&](const RelaxEdgeCandidate &c)
                {
                    if (c.newDist == INF)
                        return false;
                    if (c.newDist > minWeight)
                        return false;
                    return c.newDist < distances[c.dst];
                });

            if (filteredCandidates.empty())
                break;

            // Group by destination vertex
            auto grouped = GroupBy<VID, RelaxEdgeCandidate, std::hash<VID>>(
                filteredCandidates,
                [](const RelaxEdgeCandidate &c)
                {
                    return c.dst;
                });

            // Aggregate per destination: choose minimal newDist
            auto updates = Aggregate<decltype(grouped), RelaxUpdate>(
                grouped,
                [&](const VID &dst,
                    const std::vector<RelaxEdgeCandidate> &bucket) -> RelaxUpdate
                {
                    uint32_t best = distances[dst];
                    for (const auto &c : bucket)
                    {
                        if (c.newDist < best)
                            best = c.newDist;
                    }
                    return RelaxUpdate{dst, best};
                });

            // Apply updates, build next frontier
            std::fill(nextActive.begin(), nextActive.end(), 0);
            bool anyUpdated = false;

            for (const auto &u : updates)
            {
                if (u.bestDist < distances[u.dst])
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

        outWeights.assign(static_cast<size_t>(targetEnd - targetStart), MAX_WEIGHT);
        bool found = false;

        for (VID idx = targetStart; idx < targetEnd; ++idx)
        {
            VID workerVid = compWorkers.value[idx];
            uint32_t d = distances[workerVid];

            // Only keep distances not exceeding current minWeight
            if (d <= minWeight && d != INF)
            {
                outWeights[static_cast<size_t>(idx - targetStart)] = d;
                if (d < minWeight)
                    minWeight = d; // keep minimum among all workers
                found = true;
            }
        }

        weights = outWeights;
        return found;
    }

    inline bool shortestPathWeightBellmanFordBatchGPU_Op(
        const GPUPipelineContext &ctx,
        GPUReusableBuffers &buf,
        uint32_t &minWeight,
        VID start,
        VID targetStart,
        VID targetEnd,
        const BI::EdgePack &compWorkers,
        std::vector<uint32_t> &weights,
        GPU::StreamExecutor &streams)
    {
        const VID totalVertices = ctx.personNum;
        const uint32_t INF = std::numeric_limits<uint32_t>::max();

        if (totalVertices == 0)
            return false;

        (void)compWorkers;

        auto lgHandle = streams.next();
        auto smHandle = streams.next();
        cudaStream_t lgStream = lgHandle.stream;
        cudaStream_t smStream = smHandle.stream;
        cudaStream_t reduceStream = lgStream;

        Projection<uint32_t>(
            totalVertices,
            makeSelector([INF] __device__(uint32_t)
                         { return INF; }),
            buf.distances,
            reduceStream);

        cudaMemsetAsync(buf.active.data, 0, static_cast<size_t>(totalVertices) * sizeof(uint8_t), reduceStream);
        cudaMemsetAsync(buf.nextActive.data, 0, static_cast<size_t>(totalVertices) * sizeof(uint8_t), reduceStream);

        const uint8_t one = 1;
        const uint32_t zero = 0;
        cudaMemcpyAsync(buf.active.data + start, &one, sizeof(uint8_t), cudaMemcpyHostToDevice, reduceStream);
        cudaMemcpyAsync(buf.distances.data + start, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice, reduceStream);

        if (smStream != reduceStream)
        {
            auto initEvent = streams.record_event(lgHandle);
            streams.wait_on(smHandle, initEvent);
        }

        for (VID iter = 0; iter < totalVertices - 1; ++iter)
        {
            cudaMemsetAsync(buf.relaxCounter.data, 0, sizeof(uint32_t), reduceStream);
            cudaMemsetAsync(buf.nextActive.data, 0, static_cast<size_t>(totalVertices) * sizeof(uint8_t), reduceStream);

            if (smStream != reduceStream)
            {
                auto resetEvent = streams.record_event(lgHandle);
                streams.wait_on(smHandle, resetEvent);
            }

            auto srcFilter = [activePtr = buf.active.data,
                              distPtr = buf.distances.data,
                              minW = minWeight] __device__(uint32_t local_id)
            {
                return activePtr[local_id] != 0 && distPtr[local_id] <= minW;
            };

            NullFilter dstFilter;

            auto process = [distPtr = buf.distances.data,
                            counter = buf.relaxCounter.data,
                            out = buf.relaxCandidates.data,
                            edgeScoreDev = ctx.edgeScoreMap,
                            minW = minWeight] __device__(uint32_t local_id, VID dst)
            {
                const VID src = static_cast<VID>(local_id);
                uint32_t currentDist = distPtr[src];
                if (currentDist > minW)
                    return;

                uint32_t w = findEdgeScore(edgeScoreDev, src, dst);
                if (w == 0)
                    return;

                uint32_t newDist = currentDist + w;
                if (newDist > minW)
                    return;

                uint32_t idx = atomicAdd(counter, 1u);
                out[idx] = RelaxEdgeCandidate{dst, newDist};
            };

            TraversalEdges<VID>(ctx.knowsLg, 0, totalVertices, 0, ctx.knowsLg.numEdges(),
                                srcFilter, dstFilter, process, lgStream);

            TraversalEdges<VID>(ctx.knowsSm, 0, totalVertices, 0, ctx.knowsSm.numEdges(),
                                srcFilter, dstFilter, process, smStream);

            if (smStream != reduceStream)
            {
                auto smEvent = streams.record_event(smHandle);
                streams.wait_on(lgHandle, smEvent);
            }

            buf.relaxCandidates.setsize(buf.relaxCounter.data, reduceStream);
            cudaMemcpyAsync(buf.hostCounter.data, buf.relaxCounter.data, sizeof(uint32_t), cudaMemcpyDeviceToHost, reduceStream);
            cudaStreamSynchronize(reduceStream);

            uint32_t candidateCount = buf.hostCounter[0];
            if (candidateCount == 0)
                break;

            auto pred = [distPtr = buf.distances.data] __device__(const RelaxEdgeCandidate &c)
            { return c.newDist < distPtr[c.dst]; };

            GPU::Filter(buf.relaxCandidates, pred, buf.filteredCandidates, reduceStream);

            cudaStreamSynchronize(reduceStream);
            if (buf.filteredCandidates.size() == 0)
                break;

            auto groups = GroupBy<VID, RelaxEdgeCandidate>(
                buf.filteredCandidates,
                makeSelector([] __device__(const RelaxEdgeCandidate &c)
                             { return c.dst; }),
                reduceStream);

            buf.relaxUpdates.free(reduceStream);
            buf.relaxUpdates = Aggregate<VID, RelaxEdgeCandidate, RelaxUpdate>(
                groups,
                makeAggregator([] __device__(const VID &dst, const RelaxEdgeCandidate *vals, uint32_t size)
                               {
                                   uint32_t best = vals[0].newDist;
                                   for (uint32_t i = 1; i < size; ++i)
                                       if (vals[i].newDist < best)
                                           best = vals[i].newDist;
                                   return RelaxUpdate{dst, best}; }),
                reduceStream);

            groups.free(reduceStream);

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
                reduceStream);

            buf.hostActiveCount[0] = 0;
            Aggregate(buf.nextActive, makePredicate([] __device__(uint8_t v)
                                                    { return v != 0; }),
                      buf.hostActiveCount.data, reduceStream);
            cudaStreamSynchronize(reduceStream);
            if (buf.hostActiveCount[0] == 0)
                break;

            cudaMemcpyAsync(buf.active.data, buf.nextActive.data,
                            static_cast<size_t>(totalVertices) * sizeof(uint8_t),
                            cudaMemcpyDeviceToDevice, reduceStream);
        }

        size_t targetCount = static_cast<size_t>(targetEnd - targetStart);
        weights.assign(targetCount, MAX_WEIGHT);
        bool found = false;

        if (targetCount > 0)
        {
            Projection<uint32_t>(
                static_cast<uint32_t>(targetCount),
                makeSelector([distPtr = buf.distances.data,
                              workerPtr = ctx.compWorkersValue.data,
                              targetStart] __device__(uint32_t idx)
                             {
                                 VID worker = workerPtr[targetStart + idx];
                                 return distPtr[worker]; }),
                buf.targetDistances,
                reduceStream);

            buf.targetDistances.copyToHost(buf.hostTargetWeights.data,
                                           static_cast<uint32_t>(targetCount),
                                           reduceStream);
        }
        cudaStreamSynchronize(reduceStream);

        for (size_t i = 0; i < targetCount; ++i)
        {
            uint32_t d = buf.hostTargetWeights[i];
            if (d <= minWeight && d != INF)
            {
                weights[i] = d;
                if (d < minWeight)
                    minWeight = d;
                found = true;
            }
        }

        return found;
    }

    struct Runtime
    {
        std::unique_ptr<GPU::StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        HostReusableBuffers hostBuf;
        bool gpuStageReady{false};
        VID personCap{0};
        size_t edgeCap{0};
        VID maxWorkerSpan{0};
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        runtime.personCap = graph.personNum;
        runtime.edgeCap = graph.knowsLg.value.size() + graph.knowsSm.value.size();
        runtime.maxWorkerSpan = 0;
        for (size_t i = 0; i + 1 < graph.compWorkers.offset.size(); ++i)
        {
            VID span = graph.compWorkers.offset[i + 1] - graph.compWorkers.offset[i];
            if (span > runtime.maxWorkerSpan)
            {
                runtime.maxWorkerSpan = span;
            }
        }
        if (runtime.maxWorkerSpan == 0)
        {
            runtime.maxWorkerSpan = runtime.personCap;
        }

        if (cfg.pool_optimization)
        {
            size_t graphInputBytes =
                (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
                (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID) +
                graph.compWorkers.value.size() * sizeof(VID);
            size_t peakBytes = graphInputBytes +
                               runtime.edgeCap * (sizeof(RelaxEdgeCandidate) + sizeof(RelaxUpdate));
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(peakBytes, graphInputBytes);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<GPU::StreamExecutor>(cfg.num_streams);
        runtime.hostBuf.ensureCapacity(runtime.personCap, runtime.edgeCap, runtime.maxWorkerSpan);
        auto defaultStream = runtime.streams->at(0).stream;
        runtime.gpuBuf.ensureCapacity(runtime.personCap, runtime.edgeCap, runtime.maxWorkerSpan, defaultStream);
    }

    inline void ensureGpuRuntime(Runtime &runtime, Graph &graph)
    {
        if (runtime.gpuStageReady)
        {
            return;
        }
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : runtime.streams->at(0).stream;
        runtime.gpuStage.launch(graph, edgeScoreMap, stageStream);
        runtime.gpuStageReady = true;
    }

    inline void releaseRuntime(Runtime &runtime)
    {
        if (runtime.streams == nullptr)
        {
            return;
        }

        auto defaultStream = runtime.streams->at(0).stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultStream;
        runtime.gpuBuf.release(defaultStream);
        if (runtime.gpuStageReady)
        {
            runtime.gpuStage.release(stageStream);
            runtime.gpuStageReady = false;
        }
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        using namespace GLAP;
        using namespace GLAP::CPU;
        using namespace GLAP::GPU;
        using namespace GLAP::Hybrid;
        using namespace BI;

        auto &orgMap = graph.orgMap;
        auto &personVidMap = graph.personID2VID;
        auto &person = graph.person;
        auto &compWorkers = graph.compWorkers;

        if (edgeScoreMap.offset.empty())
        {
            precompute(graph);
        }
        ensureGpuRuntime(runtime, graph);

        const VID personCap = runtime.personCap;
        const size_t edgeCap = runtime.edgeCap;
        const VID maxWorkerSpan = runtime.maxWorkerSpan;

        size_t graphInputBytes =
            (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
            (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID) +
            edgeScoreMap.offset.size() * sizeof(uint32_t) +
            edgeScoreMap.value.size() * sizeof(VID) +
            edgeScoreMap.score.size() * sizeof(uint32_t) +
            static_cast<size_t>(graph.personNum) * sizeof(VID) +
            graph.compWorkers.value.size() * sizeof(VID);

        size_t pathBytes = static_cast<size_t>(personCap) * (sizeof(uint32_t) + 2 * sizeof(uint8_t) + sizeof(RelaxUpdate)) +
                           edgeCap * sizeof(RelaxEdgeCandidate) +
                           static_cast<size_t>(maxWorkerSpan) * sizeof(uint32_t);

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

            VID company = orgMap.at(param.company);
            VID person2 = personVidMap[param.person2Id];

            VID worker_idx_begin, worker_idx_end;
            std::tie(worker_idx_begin, worker_idx_end) = GetRangeFromIndex(compWorkers, company);

            std::vector<Result> results;

            if (worker_idx_begin >= worker_idx_end)
            {
                printParam(pi, param);
                printResults(results);
                continue;
            }

            std::vector<OperationType> plan = {OperationType::Traversal};
            std::vector<ScheduleInfo> infos(plan.size());
            infos[0] = ScheduleInfo(graphInputBytes + pathBytes, OperationType::Traversal, DataComplexity::Simple);
            const size_t knows_lg_edges = static_cast<size_t>(graph.knowsLg.value.size());
            const size_t knows_sm_edges = static_cast<size_t>(graph.knowsSm.value.size());
            const size_t traversal_edges = knows_lg_edges > knows_sm_edges ? knows_lg_edges : knows_sm_edges;
            infos[0].src = static_cast<size_t>(personCap);
            infos[0].edges = traversal_edges;
            infos[0].atomic_process = true;
            attachStagingProbe(infos[0], gpuStage.staging, gpuStage.stagedBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec path{{0}, graphInputBytes + pathBytes, DataComplexity::Simple};

            DynamicScheduler dynSched(scheduler, plan, infos, {path});
            auto s_path = dynSched.decideNext();
            if (s_path.waitBeforeExecute && s_path.waitFn)
                s_path.waitFn();

            uint32_t global_min_weight = 40u * static_cast<uint32_t>(personCap);
            std::vector<uint32_t> weightsPerTarget;

            if (s_path.backend == Backend::GPU)
            {
                if (s_path.waitBeforeExecute && s_path.waitFn)
                    s_path.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                if (shortestPathWeightBellmanFordBatchGPU_Op(
                        gpuStage,
                        gpuBuf,
                        global_min_weight,
                        person2,
                        worker_idx_begin,
                        worker_idx_end,
                        compWorkers,
                        weightsPerTarget,
                        streams))
                {
                    for (VID idx = worker_idx_begin; idx < worker_idx_end; ++idx)
                    {
                        uint32_t w = weightsPerTarget[static_cast<size_t>(idx - worker_idx_begin)];
                        if (w == global_min_weight)
                        {
                            VID workerVid = compWorkers.value[idx];
                            results.emplace_back(Result{person.id[workerVid], global_min_weight});
                        }
                    }
                }
            }
            else
            {
                if (shortestPathWeightBellmanFordBatchCPU_Op(
                        edgeScoreMap,
                        hostBuf,
                        global_min_weight,
                        person2,
                        worker_idx_begin,
                        worker_idx_end,
                        compWorkers,
                        weightsPerTarget,
                        graph))
                {
                    for (VID idx = worker_idx_begin; idx < worker_idx_end; ++idx)
                    {
                        uint32_t w = weightsPerTarget[static_cast<size_t>(idx - worker_idx_begin)];
                        if (w == global_min_weight)
                        {
                            VID workerVid = compWorkers.value[idx];
                            results.emplace_back(Result{person.id[workerVid], global_min_weight});
                        }
                    }
                }
            }

            dynSched.commit(s_path, pathBytes);

            if (!results.empty())
            {
                const size_t k = std::min(results.size(), static_cast<size_t>(LIMIT));
                auto top = GLAP::CPU::TopK<Result>(results, k);
                results.swap(top);
            }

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
} // namespace BI20
