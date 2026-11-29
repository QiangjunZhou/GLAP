#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI19
{
    using namespace BI;

    // Param - city1Id:ID|city2Id:ID
    struct Param
    {
        ID city1Id;
        ID city2Id;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-19" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID city1Id = stoID(fields[0]);
            ID city2Id = stoID(fields[1]);
            params.emplace_back(Param{city1Id, city2Id});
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
        printf("%d-Parameter: %lu %lu\n", pi, param.city1Id, param.city2Id);
    }
}

/* Main function */
namespace BI19
{
    static const int MAX_WEIGHT = 100;

    struct Result
    {
        ID person1Id;
        ID person2Id;
        uint32_t totalWeight;

        /* operator< for sorting by
         * person1.id ↑
         * person2.id ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (person1Id != other.person1Id)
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
            printf("\t%lu,%lu,%u\n", result.person1Id, result.person2Id, result.totalWeight);
        }
        printf("\n");
    }

    /* BI19: Interaction path between cities
     * description:
     * Given two Cities with IDs $city1Id, $city2Id, find Persons person1, person2 living in
     * these Cities (respectively) with the cheapest interaction path between them.
     *
     * The cheapest path is equivalent to the weighted shortest path.
     * It is computed on a subgraph of the Person-knows-Person graph with the edge weights
     * based on the number of interactions.
     * An interaction is a direct reply Comments from one Person to Messages by the other Person.
     * Only knows edges with at least one interaction between their endpoint Persons are considered.
     * For these, the  weight of a knows edge is defined as: max(round(40 − sqrt(numInteractions)), 1)
     *
     * If there are multiple pairs of people with cheapest paths that have the same total weight,
     * return all of them.
     *
     * Note: Interactions are counted both ways, e.g. if Alice knows Bob,
     * Alice writes 2 reply Comments to Bob’s Messages and Bob writes 3 reply Comments to Alice’s Messages,
     * their total number of interactions is 5 and the weight of the knows edge is 38.
     *
     * Remark: Determinism is ensured by using square root followed by rounding.
     * For all integers between 1 and 100 000, the square root’s fractional part is more than 10e-5 from 0.5,
     * where the rounding could be non-determinstic based on floating point inaccuracies.
     * As 10e-5 is significantly larger than the machine epsilon of IEEE 754 floats (both 32- and 64-bit),
     * the floating point inaccuracies have no chance to affect the derived integer edge weights.
     */

}

namespace BI19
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

    typedef struct EdgeScore
    {
        BI::VID neighbor;
        uint32_t score;
    } EdgeScore;

    using ScoreMap = std::unordered_map<BI::VID, std::vector<EdgeScore>>;

    // Precomputation
    EdgeScoreMap edgeScoreMap;

    void getReplyTo(std::vector<BI::VID> &replyTo, BI::Graph &graph)
    {
        auto personNum = graph.personNum;

        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        auto &postCmt = graph.postCmt;
        auto &cmtSubCmt = graph.cmtSubCmt;

        for (auto i = 0; i < personNum; i++)
        {
            auto post_start = personPost.offset[i];
            auto post_end = personPost.offset[i + 1];
            for (auto j = post_start; j < post_end; j++)
            {
                auto post_vid = personPost.value[j];
                BI::VID cmt_idx;
                if (postCmt.getMapValue(post_vid, cmt_idx))
                {
                    auto cmt_start = postCmt.offset[cmt_idx];
                    auto cmt_end = cmt_start + postCmt.num[cmt_idx];
                    std::fill(replyTo.begin() + cmt_start, replyTo.begin() + cmt_end, i + 1);
                }
            }

            auto cmt_start = personCmt.offset[i];
            auto cmt_end = personCmt.offset[i + 1];
            for (auto j = cmt_start; j < cmt_end; j++)
            {
                auto cmt_vid = personCmt.value[j];
                BI::VID sub_idx;
                if (cmtSubCmt.getMapValue(cmt_vid, sub_idx))
                {
                    auto sub_start = cmtSubCmt.offset[sub_idx + 1];
                    auto sub_end = sub_start + cmtSubCmt.num[sub_idx];
                    std::fill(replyTo.begin() + sub_start, replyTo.begin() + sub_end, i + 1);
                }
            }
        }
    }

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

    void precompute(BI::Graph &graph)
    {
        auto personNum = graph.personNum;
        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        auto &personCmt = graph.personCmt;

        ScoreMap scoreMap;

        // replyTo: comment -> person vid + 1
        std::vector<BI::VID> replyTo(graph.commentNum, 0);
        getReplyTo(replyTo, graph);

        for (auto per1_vid = 0; per1_vid < personNum; per1_vid++)
        {
            auto per2_start = knowsLg.offset[per1_vid];
            auto per2_end = knowsLg.offset[per1_vid + 1];
            auto per2_sm_s = knowsSm.offset[per1_vid];
            auto per2_sm_e = knowsSm.offset[per1_vid + 1];
            auto cmt_start = personCmt.offset[per1_vid];
            auto cmt_end = personCmt.offset[per1_vid + 1];
            for (auto cmt_i = cmt_start; cmt_i < cmt_end; cmt_i++)
            {
                auto cmt_vid = personCmt.value[cmt_i];
                if (replyTo[cmt_vid] == 0)
                    continue;
                auto reply_to = replyTo[cmt_vid] - 1;
                if (reply_to > per1_vid)
                {
                    auto it = std::find(knowsLg.value.begin() + per2_start, knowsLg.value.begin() + per2_end, reply_to);
                    if (it != knowsLg.value.begin() + per2_end)
                    {
                        addEdgeScore(scoreMap, per1_vid, reply_to, 1);
                    }
                }
                else
                {
                    auto it = std::find(knowsSm.value.begin() + per2_sm_s, knowsSm.value.begin() + per2_sm_e, reply_to);
                    if (it != knowsSm.value.begin() + per2_sm_e)
                    {
                        addEdgeScore(scoreMap, reply_to, per1_vid, 1);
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
                        auto weight = round(40 - sqrt(edge.score)) > 1 ? round(40 - sqrt(edge.score)) : 1;
                        scores.emplace_back(weight);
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
                          scoreMap.score.size() * sizeof(uint32_t);

            staging.begin(stageStream, stagedBytes);

            knowsLg.copyFromHost(graph.knowsLg.offset, graph.knowsLg.value, stageStream);
            knowsSm.copyFromHost(graph.knowsSm.offset, graph.knowsSm.value, stageStream);
            edgeScoreMap.copyFromHost(scoreMap, graph.personNum);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            knowsLg.free(stream);
            knowsSm.free(stream);
            edgeScoreMap.free(stream);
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
        std::vector<uint32_t> &weights,
        const BI::Graph &graph)
    {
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
        auto &updates = buf.updates;
        auto &outWeights = buf.weights;

        distances[start] = 0;
        active[start] = 1;

        auto relaxFromEdgePack = [&](const BI::EdgePack &knows)
        {
            if (knows.value.empty())
                return;

            auto local = TraversalEdges(
                knows,
                0, totalVertices,
                [&](VID src)
                {
                    return active[src] != 0 && distances[src] <= minWeight;
                },
                [&](VID)
                {
                    return true;
                },
                [&](VID src, VID dst) -> RelaxEdgeCandidate
                {
                    uint32_t w = findEdgeScoreMap(edgeScoreMap, src, dst);
                    if (w == 0)
                        return RelaxEdgeCandidate{dst, INF};

                    uint32_t newDist = distances[src] + w;
                    return RelaxEdgeCandidate{dst, newDist};
                },
                knows.value.size());

            candidates.insert(candidates.end(), local.begin(), local.end());
        };

        for (VID iter = 0; iter < totalVertices - 1; ++iter)
        {
            auto activeCount = Aggregate<uint8_t>(
                active,
                [](uint8_t flag)
                {
                    return flag != 0;
                });

            if (activeCount == 0)
                break;

            candidates.clear();

            relaxFromEdgePack(knowsLg);
            relaxFromEdgePack(knowsSm);

            if (candidates.empty())
                break;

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

            auto grouped = GroupBy<VID, RelaxEdgeCandidate, std::hash<VID>>(
                filteredCandidates,
                [](const RelaxEdgeCandidate &c)
                {
                    return c.dst;
                });

            updates = Aggregate<decltype(grouped), RelaxUpdate>(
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

        for (VID target = targetStart; target < targetEnd; ++target)
        {
            uint32_t d = distances[target];
            if (d <= minWeight && d != INF)
            {
                outWeights[static_cast<size_t>(target - targetStart)] = d;
                if (d < minWeight)
                    minWeight = d;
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
        std::vector<uint32_t> &weights,
        GPU::StreamExecutor &streams)
    {
        const VID totalVertices = ctx.personNum;
        const uint32_t INF = std::numeric_limits<uint32_t>::max();

        if (totalVertices == 0)
            return false;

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
        if (targetCount > 0)
        {
            cudaMemcpyAsync(buf.hostTargetWeights.data,
                            buf.distances.data + targetStart,
                            targetCount * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost,
                            reduceStream);
        }
        cudaStreamSynchronize(reduceStream);

        weights.assign(targetCount, MAX_WEIGHT);
        bool found = false;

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
        std::vector<Result> results;
        std::vector<uint32_t> weightsPerTarget;
        bool gpuStageReady{false};
        VID personCap{0};
        size_t edgeCap{0};
        VID maxCitySpan{0};
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        runtime.personCap = graph.personNum;
        runtime.edgeCap = graph.knowsLg.value.size() + graph.knowsSm.value.size();
        runtime.maxCitySpan = 0;
        for (size_t i = 0; i + 1 < graph.cityPerson.offset.size(); ++i)
        {
            VID span = graph.cityPerson.offset[i + 1] - graph.cityPerson.offset[i];
            if (span > runtime.maxCitySpan)
            {
                runtime.maxCitySpan = span;
            }
        }
        if (runtime.maxCitySpan == 0)
        {
            runtime.maxCitySpan = runtime.personCap;
        }

        if (cfg.pool_optimization)
        {
            size_t graphInputBytes =
                (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
                (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID);
            size_t peakBytes = graphInputBytes +
                               runtime.edgeCap * (sizeof(RelaxEdgeCandidate) + sizeof(RelaxUpdate));
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(peakBytes, graphInputBytes);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<GPU::StreamExecutor>(cfg.num_streams);
        runtime.hostBuf.ensureCapacity(runtime.personCap, runtime.edgeCap, runtime.maxCitySpan);
        runtime.results.reserve(runtime.maxCitySpan);
        runtime.weightsPerTarget.reserve(runtime.maxCitySpan);
        auto defaultStream = runtime.streams->at(0).stream;
        runtime.gpuBuf.ensureCapacity(runtime.personCap, runtime.edgeCap, runtime.maxCitySpan, defaultStream);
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
        auto &cityVidMap = graph.placeID2VID;
        auto &person = graph.person;
        auto &cityPerson = graph.cityPerson;

        if (edgeScoreMap.offset.empty())
        {
            precompute(graph);
        }
        ensureGpuRuntime(runtime, graph);

        const VID personCap = runtime.personCap;
        const size_t edgeCap = runtime.edgeCap;

        size_t graphInputBytes =
            (graph.knowsLg.offset.size() + graph.knowsSm.offset.size()) * sizeof(uint32_t) +
            (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(VID) +
            edgeScoreMap.offset.size() * sizeof(uint32_t) +
            edgeScoreMap.value.size() * sizeof(VID) +
            edgeScoreMap.score.size() * sizeof(uint32_t) +
            static_cast<size_t>(graph.personNum) * sizeof(VID);

        size_t pathBytes = static_cast<size_t>(personCap) * (sizeof(uint32_t) + 2 * sizeof(uint8_t) + sizeof(RelaxUpdate)) +
                           edgeCap * sizeof(RelaxEdgeCandidate);

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;
        auto &results = runtime.results;
        auto &weightsPerTarget = runtime.weightsPerTarget;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];

            VID city_vid1 = cityVidMap.at(param.city1Id);
            VID city_vid2 = cityVidMap.at(param.city2Id);

            VID per1_vid_start, per1_vid_end;
            VID per2_vid_start, per2_vid_end;

            std::tie(per1_vid_start, per1_vid_end) = GetRangeFromIndex(cityPerson, city_vid1);
            std::tie(per2_vid_start, per2_vid_end) = GetRangeFromIndex(cityPerson, city_vid2);

            results.clear();

            if (per1_vid_start >= per1_vid_end ||
                per2_vid_start >= per2_vid_end)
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

            weightsPerTarget.clear();
            size_t targetCount = static_cast<size_t>(per2_vid_end - per2_vid_start);
            if (weightsPerTarget.capacity() < targetCount)
            {
                weightsPerTarget.reserve(targetCount);
            }

            if (s_path.backend == Backend::GPU)
            {
                if (s_path.waitBeforeExecute && s_path.waitFn)
                    s_path.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                for (VID per1_vid = per1_vid_start; per1_vid < per1_vid_end; ++per1_vid)
                {
                    uint32_t batch_min_weight = global_min_weight;

                    if (shortestPathWeightBellmanFordBatchGPU_Op(
                            gpuStage,
                            gpuBuf,
                            batch_min_weight,
                            per1_vid,
                            per2_vid_start,
                            per2_vid_end,
                            weightsPerTarget,
                            streams))
                    {
                        if (batch_min_weight < global_min_weight)
                        {
                            global_min_weight = batch_min_weight;
                            results.clear();
                        }

                        for (VID per2_vid = per2_vid_start; per2_vid < per2_vid_end; ++per2_vid)
                        {
                            uint32_t w = weightsPerTarget[static_cast<size_t>(
                                per2_vid - per2_vid_start)];
                            if (w == batch_min_weight)
                            {
                                results.emplace_back(Result{person.id[per1_vid], person.id[per2_vid], w});
                            }
                        }
                    }
                }
            }
            else
            {
                for (VID per1_vid = per1_vid_start; per1_vid < per1_vid_end; ++per1_vid)
                {
                    uint32_t batch_min_weight = global_min_weight;

                    if (shortestPathWeightBellmanFordBatchCPU_Op(
                            edgeScoreMap,
                            hostBuf,
                            batch_min_weight,
                            per1_vid,
                            per2_vid_start,
                            per2_vid_end,
                            weightsPerTarget,
                            graph))
                    {
                        if (batch_min_weight < global_min_weight)
                        {
                            global_min_weight = batch_min_weight;
                            results.clear();
                        }

                        for (VID per2_vid = per2_vid_start;
                             per2_vid < per2_vid_end;
                             ++per2_vid)
                        {
                            uint32_t w = weightsPerTarget[static_cast<size_t>(
                                per2_vid - per2_vid_start)];
                            if (w == batch_min_weight)
                            {
                                results.emplace_back(Result{person.id[per1_vid], person.id[per2_vid], w});
                            }
                        }
                    }
                }
            }

            dynSched.commit(s_path, pathBytes);

            if (!results.empty())
            {
                auto sorted = CPU::TopK<BI19::Result>(results, results.size());
                results.swap(sorted);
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
} // namespace BI19
