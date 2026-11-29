#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI14
{
    using namespace BI;

    // Param - country1:STRING|country2:STRING
    struct Param
    {
        LongString country1;
        LongString country2;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-14" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString country1 = fields[0];
            LongString country2 = fields[1];
            params.emplace_back(Param{country1, country2});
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
        printf("%d-Parameter: %s %s\n", pi, param.country1.c_str(), param.country2.c_str());
    }
}

/* Main function */
namespace BI14
{
    static const int LIMIT = 100;

    struct Result
    {
        ID person1ID;
        ID person2ID;
        LongString city1Name;
        uint32_t score;

        /* operator< for sorting by
         * score ↓
         * person1.id ↑
         * person2.id ↑
         */
        bool operator<(const Result &other) const
        {
            if (score != other.score)
                return score > other.score;
            else if (person1ID != other.person1ID)
                return person1ID < other.person1ID;
            else
                return person2ID < other.person2ID;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu,%lu,%s,%u\n", result.person1ID, result.person2ID, BI::csvEscape(result.city1Name).c_str(), result.score);
        }
        printf("\n");
    }

    /* BI14: International dialog
     * description:
     * Consider all pairs of people (person1, person2) such that
     * (1) they know each other,
     * (2) one is located in a City of $country1, and
     * (3) the other is located in a City of $country2.
     * For each City of $country1, return the highest scoring pair.
     * If there are multiple top-scoring pairs in a city,
     * return the pair with the lowest (person1.id, person2.id) using a lexicographical ordering.
     *
     * The score of a pair is defined as the sum of the subscores awarded for the following kinds of interaction.
     * The initial value is score = 0.
     *
     * 1. person1 has created a reply Comment to at least one Message by person2: score += 4
     * 2. person1 has created at least one Message that person2 has created a reply to: score += 1
     * 3. person1 liked at least one Message by person2: score += 10
     * 4. person1 has created at least one Message that was liked by person2: score += 1
     *
     * Consequently, the maximum score a pair can obtain is: 4 + 1 + 10 + 1 = 16.
     *
     */

}

namespace BI14
{
    using namespace GLAP;
    using namespace GLAP::Hybrid;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace BI;

    // Raw pair with city, person, score
    struct PairScoreRecord
    {
        VID cityVid;    // city of person1
        VID person1Vid; // in country1
        VID person2Vid; // in country2
        uint32_t score; // 0..16
    };

    // Compare two PairScoreRecord
    inline bool isBetterPair(
        const PairScoreRecord &a,
        const PairScoreRecord &b,
        const std::vector<ID> &personId)
    {
        if (a.score != b.score)
            return a.score > b.score;

        ID a1 = personId[a.person1Vid];
        ID b1 = personId[b.person1Vid];
        if (a1 != b1)
            return a1 < b1;

        ID a2 = personId[a.person2Vid];
        ID b2 = personId[b.person2Vid];
        return a2 < b2;
    }

    inline bool hasReply(BI::VID msgVid, BI::RangeNumMap &msgCmt,
                         BI::VID cmtStart, BI::VID cmtEnd, BI::EdgePack &personCmt,
                         uint32_t msgIsCmt)
    {
        BI::VID cmt_idx;
        BI::VID target_start, target_end;
        if (msgCmt.getMapValue(msgVid, cmt_idx))
        {
            target_start = msgCmt.offset[cmt_idx + msgIsCmt];
            target_end = target_start + msgCmt.num[cmt_idx];
            for (auto cmt_i = cmtStart; cmt_i < cmtEnd; cmt_i++)
            {
                auto cmt_vid = personCmt.value[cmt_i];
                if (target_start <= cmt_vid && cmt_vid < target_end)
                {
                    return true;
                }
            }
        }
        return false;
    }

    inline bool isLiker(BI::VID perVid, BI::VID msgStart, BI::VID msgEnd,
                        BI::EdgePack &personMsg, BI::EdgePack &msgLikers)
    {
        for (auto msg_i = msgStart; msg_i < msgEnd; msg_i++)
        {
            auto msg_vid = personMsg.value[msg_i];
            auto liker_start = msgLikers.offset[msg_vid];
            auto liker_end = msgLikers.offset[msg_vid + 1];
            for (auto liker_i = liker_start; liker_i < liker_end; liker_i++)
            {
                auto liker_vid = msgLikers.value[liker_i];
                if (liker_vid == perVid)
                    return true;
            }
        }
        return false;
    }

    // Compute the 0..16 score for a person pair
    inline uint32_t computePairScoreCPU(
        VID per_vid1,
        VID per_vid2,
        const EdgePack &personPost,
        const EdgePack &personCmt,
        RangeNumMap &postCmt,
        RangeNumMap &cmtSubCmt,
        const EdgePack &postLikers,
        const EdgePack &cmtLikers)
    {
        uint32_t score = 0;

        // p1
        auto post_start1 = personPost.offset[per_vid1];
        auto post_end1 = personPost.offset[per_vid1 + 1];
        auto cmt_start1 = personCmt.offset[per_vid1];
        auto cmt_end1 = personCmt.offset[per_vid1 + 1];

        // p2
        auto post_start2 = personPost.offset[per_vid2];
        auto post_end2 = personPost.offset[per_vid2 + 1];
        auto cmt_start2 = personCmt.offset[per_vid2];
        auto cmt_end2 = personCmt.offset[per_vid2 + 1];

        // case 1: person1 replies to person2
        bool flag1 = false;
        for (auto post_i2 = post_start2; post_i2 < post_end2; ++post_i2)
        {
            auto post_vid2 = personPost.value[post_i2];
            if (hasReply(post_vid2, postCmt, cmt_start1, cmt_end1, const_cast<EdgePack &>(personCmt), 0))
            {
                score += 4;
                flag1 = true;
                break;
            }
        }
        if (!flag1)
        {
            for (auto cmt_i2 = cmt_start2; cmt_i2 < cmt_end2; ++cmt_i2)
            {
                auto cmt_vid2 = personCmt.value[cmt_i2];
                if (hasReply(cmt_vid2, cmtSubCmt, cmt_start1, cmt_end1, const_cast<EdgePack &>(personCmt), 1))
                {
                    score += 4;
                    flag1 = true;
                    break;
                }
            }
        }

        // case 2: person2 replies to person1
        bool flag2 = false;
        for (auto post_i1 = post_start1; post_i1 < post_end1; ++post_i1)
        {
            auto post_vid1 = personPost.value[post_i1];
            if (hasReply(post_vid1, postCmt, cmt_start2, cmt_end2, const_cast<EdgePack &>(personCmt), 0))
            {
                score += 1;
                flag2 = true;
                break;
            }
        }
        if (!flag2)
        {
            for (auto cmt_i1 = cmt_start1; cmt_i1 < cmt_end1; ++cmt_i1)
            {
                auto cmt_vid1 = personCmt.value[cmt_i1];
                if (hasReply(cmt_vid1, cmtSubCmt, cmt_start2, cmt_end2, const_cast<EdgePack &>(personCmt), 1))
                {
                    score += 1;
                    flag2 = true;
                    break;
                }
            }
        }

        // case 3: person1 likes person2's messages
        if (isLiker(per_vid1, post_start2, post_end2, const_cast<EdgePack &>(personPost), const_cast<EdgePack &>(postLikers)))
        {
            score += 10;
        }
        else if (isLiker(per_vid1, cmt_start2, cmt_end2, const_cast<EdgePack &>(personCmt), const_cast<EdgePack &>(cmtLikers)))
        {
            score += 10;
        }

        // case 4: person2 likes person1's messages
        if (isLiker(per_vid2, post_start1, post_end1, const_cast<EdgePack &>(personPost), const_cast<EdgePack &>(postLikers)))
        {
            score += 1;
        }
        else if (isLiker(per_vid2, cmt_start1, cmt_end1, const_cast<EdgePack &>(personCmt), const_cast<EdgePack &>(cmtLikers)))
        {
            score += 1;
        }

        return score;
    }

    // Device-side helpers (no custom kernels; used inside generic Operations)
    __device__ inline bool hasReplyDevice(
        uint32_t msgVid,
        const RangeNumMapCUDA &msgCmt,
        const DeviceEdgeCSR<VID> &personCmt,
        uint32_t cmtStart,
        uint32_t cmtEnd,
        uint32_t msgIsCmt)
    {
        if (msgVid >= msgCmt.idx_size)
            return false;
        uint32_t idx = msgCmt.idx_plus_one[msgVid];
        if (idx == 0)
            return false;

        uint32_t start = msgCmt.offset[idx + msgIsCmt];
        uint32_t len = msgCmt.num[idx];
        uint32_t end = start + len;

        const auto *cmtVals = personCmt.dst.data;
        for (uint32_t i = cmtStart; i < cmtEnd; ++i)
        {
            uint32_t cmtVid = cmtVals[i];
            if (cmtVid >= start && cmtVid < end)
                return true;
        }
        return false;
    }

    __device__ inline bool isLikerDevice(
        uint32_t perVid,
        uint32_t msgStart,
        uint32_t msgEnd,
        const DeviceEdgeCSR<VID> &personMsg,
        const DeviceEdgeCSR<VID> &msgLikers)
    {
        const auto *msgVals = personMsg.dst.data;
        const auto *likerOffset = msgLikers.offsets.data;
        const auto *likerVals = msgLikers.dst.data;

        for (uint32_t msgIdx = msgStart; msgIdx < msgEnd; ++msgIdx)
        {
            uint32_t msgVid = msgVals[msgIdx];
            uint32_t lStart = likerOffset[msgVid];
            uint32_t lEnd = likerOffset[msgVid + 1];
            for (uint32_t li = lStart; li < lEnd; ++li)
            {
                if (likerVals[li] == perVid)
                    return true;
            }
        }
        return false;
    }

    __device__ inline uint32_t computePairScoreDevice(
        uint32_t per_vid1,
        uint32_t per_vid2,
        const DeviceEdgeCSR<VID> &personPost,
        const DeviceEdgeCSR<VID> &personCmt,
        const RangeNumMapCUDA &postCmt,
        const RangeNumMapCUDA &cmtSubCmt,
        const DeviceEdgeCSR<VID> &postLikers,
        const DeviceEdgeCSR<VID> &cmtLikers)
    {
        uint32_t score = 0;

        uint32_t post_start1 = personPost.offsets[per_vid1];
        uint32_t post_end1 = personPost.offsets[per_vid1 + 1];
        uint32_t cmt_start1 = personCmt.offsets[per_vid1];
        uint32_t cmt_end1 = personCmt.offsets[per_vid1 + 1];

        uint32_t post_start2 = personPost.offsets[per_vid2];
        uint32_t post_end2 = personPost.offsets[per_vid2 + 1];
        uint32_t cmt_start2 = personCmt.offsets[per_vid2];
        uint32_t cmt_end2 = personCmt.offsets[per_vid2 + 1];

        bool flag1 = false;
        for (uint32_t post_i2 = post_start2; post_i2 < post_end2; ++post_i2)
        {
            uint32_t post_vid2 = personPost.dst[post_i2];
            if (hasReplyDevice(post_vid2, postCmt, personCmt, cmt_start1, cmt_end1, 0))
            {
                score += 4;
                flag1 = true;
                break;
            }
        }
        if (!flag1)
        {
            for (uint32_t cmt_i2 = cmt_start2; cmt_i2 < cmt_end2; ++cmt_i2)
            {
                uint32_t cmt_vid2 = personCmt.dst[cmt_i2];
                if (hasReplyDevice(cmt_vid2, cmtSubCmt, personCmt, cmt_start1, cmt_end1, 1))
                {
                    score += 4;
                    flag1 = true;
                    break;
                }
            }
        }

        bool flag2 = false;
        for (uint32_t post_i1 = post_start1; post_i1 < post_end1; ++post_i1)
        {
            uint32_t post_vid1 = personPost.dst[post_i1];
            if (hasReplyDevice(post_vid1, postCmt, personCmt, cmt_start2, cmt_end2, 0))
            {
                score += 1;
                flag2 = true;
                break;
            }
        }
        if (!flag2)
        {
            for (uint32_t cmt_i1 = cmt_start1; cmt_i1 < cmt_end1; ++cmt_i1)
            {
                uint32_t cmt_vid1 = personCmt.dst[cmt_i1];
                if (hasReplyDevice(cmt_vid1, cmtSubCmt, personCmt, cmt_start2, cmt_end2, 1))
                {
                    score += 1;
                    flag2 = true;
                    break;
                }
            }
        }

        if (isLikerDevice(per_vid1, post_start2, post_end2, personPost, postLikers) ||
            isLikerDevice(per_vid1, cmt_start2, cmt_end2, personCmt, cmtLikers))
        {
            score += 10;
        }

        if (isLikerDevice(per_vid2, post_start1, post_end1, personPost, postLikers) ||
            isLikerDevice(per_vid2, cmt_start1, cmt_end1, personCmt, cmtLikers))
        {
            score += 1;
        }

        return score;
    }

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> knowsLg;
        DeviceEdgeCSR<VID> knowsSm;
        DeviceEdgeCSR<VID> personPost;
        DeviceEdgeCSR<VID> personCmt;
        DeviceEdgeCSR<VID> postLikers;
        DeviceEdgeCSR<VID> cmtLikers;
        RangeNumMapCUDA postCmt;
        RangeNumMapCUDA cmtSubCmt;
        DeviceVector<ID> personId;
        DeviceVector<VID> personCity;
        DeviceVector<uint32_t> knowsLgSrc;
        DeviceVector<uint32_t> knowsSmSrc;

        StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, const std::vector<VID> &personCityHost, cudaStream_t stageStream)
        {
            const auto &personPostHost = graph.personPost;
            const auto &personCmtHost = graph.personCmt;

            stagedBytes =
                (graph.knowsLg.offset.size() + graph.knowsSm.offset.size() +
                 personPostHost.offset.size() + personCmtHost.offset.size() +
                 graph.postLikers.offset.size() + graph.cmtLikers.offset.size()) *
                    sizeof(uint32_t) +
                (graph.knowsLg.value.size() + graph.knowsSm.value.size() +
                 personPostHost.value.size() + personCmtHost.value.size() +
                 graph.postLikers.value.size() + graph.cmtLikers.value.size()) *
                    sizeof(VID) +
                (graph.postCmt.offset.size() + graph.postCmt.num.size() + graph.postNum) * sizeof(VID) +
                (graph.cmtSubCmt.offset.size() + graph.cmtSubCmt.num.size() + graph.commentNum) * sizeof(VID) +
                graph.person.id.size() * sizeof(ID) +
                personCityHost.size() * sizeof(VID) +
                (graph.knowsLg.value.size() + graph.knowsSm.value.size()) * sizeof(uint32_t);

            staging.begin(stageStream, stagedBytes);

            knowsLg.copyFromHost(graph.knowsLg.offset, graph.knowsLg.value, stageStream);
            knowsSm.copyFromHost(graph.knowsSm.offset, graph.knowsSm.value, stageStream);
            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            personCmt.copyFromHost(personCmtHost.offset, personCmtHost.value, stageStream);
            postLikers.copyFromHost(graph.postLikers.offset, graph.postLikers.value, stageStream);
            cmtLikers.copyFromHost(graph.cmtLikers.offset, graph.cmtLikers.value, stageStream);
            postCmt.copyFromHost(graph.postCmt, graph.postNum, stageStream);
            cmtSubCmt.copyFromHost(graph.cmtSubCmt, graph.commentNum, stageStream);
            personId.copyFromHost(graph.person.id, stageStream);
            personCity.copyFromHost(personCityHost, stageStream);

            knowsLgSrc.allocate(graph.knowsLg.value.size(), stageStream);
            knowsSmSrc.allocate(graph.knowsSm.value.size(), stageStream);

            GLAP::GPU::TraversalRange(
                knowsLg,
                0,
                graph.personNum,
                [srcArr = knowsLgSrc.data] __device__(uint32_t src, uint32_t start, uint32_t end)
                {
                    for (uint32_t eid = start; eid < end; ++eid)
                        srcArr[eid] = src;
                },
                stageStream);

            GLAP::GPU::TraversalRange(
                knowsSm,
                0,
                graph.personNum,
                [srcArr = knowsSmSrc.data] __device__(uint32_t src, uint32_t start, uint32_t end)
                {
                    for (uint32_t eid = start; eid < end; ++eid)
                        srcArr[eid] = src;
                },
                stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            knowsLg.free(stream);
            knowsSm.free(stream);
            personPost.free(stream);
            personCmt.free(stream);
            postLikers.free(stream);
            cmtLikers.free(stream);
            postCmt.free(stream);
            cmtSubCmt.free(stream);
            personId.free(stream);
            personCity.free(stream);
            knowsLgSrc.free(stream);
            knowsSmSrc.free(stream);
            staging.release(stream);
            stagedBytes = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<PairScoreRecord> inputPairs;
        DeviceVector<PairScoreRecord> scoredPairs;
        DeviceArray<uint8_t> cityMask1;
        DeviceArray<uint8_t> cityMask2;
        DeviceVector<uint32_t> edgeIdx;
        DeviceVector<uint32_t> filteredIdx;

        void ensureCapacity(size_t pairCap, cudaStream_t stream)
        {
            inputPairs.resize(static_cast<uint32_t>(pairCap), stream);
            scoredPairs.resize(static_cast<uint32_t>(pairCap), stream);
        }

        void release(cudaStream_t stream = 0)
        {
            inputPairs.free(stream);
            scoredPairs.free(stream);
            cityMask1.free(stream);
            cityMask2.free(stream);
            edgeIdx.free(stream);
            filteredIdx.free(stream);
        }
    };

    struct HostReusableBuffers
    {
        std::vector<PairScoreRecord> pairs;
        std::vector<PairScoreRecord> cityAgg;
        std::vector<Result> projected;
        GLAP::GPU::PinnedHostBuffer<uint8_t> cityMask1;
        GLAP::GPU::PinnedHostBuffer<uint8_t> cityMask2;

        void ensureCapacity(size_t pairCap, size_t cityCap)
        {
            pairs.reserve(pairCap);
            cityAgg.reserve(cityCap);
            projected.reserve(cityCap);
            cityMask1.allocate(cityCap);
            cityMask2.allocate(cityCap);
        }

        void reset()
        {
            pairs.clear();
            cityAgg.clear();
            projected.clear();
        }

        void resetCityMasks(size_t cityCap)
        {
            std::fill(cityMask1.begin(), cityMask1.begin() + cityCap, 0);
            std::fill(cityMask2.begin(), cityMask2.begin() + cityCap, 0);
        }

        void release()
        {
            cityMask1.free();
            cityMask2.free();
        }
    };

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        HostReusableBuffers hostBuf;
        std::vector<VID> personCityHost;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;
        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        auto &postLikers = graph.postLikers;
        auto &cmtLikers = graph.cmtLikers;
        auto &postCmt = graph.postCmt;
        auto &cmtSubCmt = graph.cmtSubCmt;
        auto &city = graph.city;
        auto &cityPerson = graph.cityPerson;

        size_t graphInputBytes = (knowsLg.offset.size() + knowsSm.offset.size() +
                                  personPost.offset.size() + personCmt.offset.size() +
                                  postLikers.offset.size() + cmtLikers.offset.size()) *
                                     sizeof(uint32_t) +
                                 (knowsLg.value.size() + knowsSm.value.size() +
                                  personPost.value.size() + personCmt.value.size() +
                                  postLikers.value.size() + cmtLikers.value.size()) *
                                     sizeof(VID) +
                                 (postCmt.offset.size() + postCmt.num.size() + graph.postNum) * sizeof(VID) +
                                 (cmtSubCmt.offset.size() + cmtSubCmt.num.size() + graph.commentNum) * sizeof(VID) +
                                 graph.person.id.size() * sizeof(ID) + city.id.size() * sizeof(VID);

        if (cfg.pool_optimization)
        {
            size_t traversalUpper = (knowsLg.value.size() + knowsSm.value.size()) * sizeof(VID);
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(graphInputBytes + traversalUpper, graphInputBytes);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.personCityHost.assign(graph.personNum, 0);
        for (VID cityVid = 0; cityVid + 1 < cityPerson.offset.size(); ++cityVid)
        {
            auto start = cityPerson.offset[cityVid];
            auto end = cityPerson.offset[cityVid + 1];
            for (VID p = start; p < end; ++p)
            {
                runtime.personCityHost[p] = cityVid;
            }
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        // auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;
        runtime.gpuStage.launch(graph, runtime.personCityHost, stageStream);
        runtime.hostBuf.ensureCapacity(std::max(knowsLg.value.size(), knowsSm.value.size()), city.id.size());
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
        runtime.gpuStage.release(stageStream);
        runtime.gpuBuf.release(defaultStream);
        runtime.hostBuf.release();
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        using namespace GLAP;
        using namespace GLAP::CPU;
        using namespace GLAP::GPU;
        using namespace GLAP::Hybrid;
        using namespace BI;

        auto &placeMap = graph.placeMap;
        auto &city = graph.city;
        auto &cnCity = graph.cntyCity;
        auto &cityPerson = graph.cityPerson;

        auto &person = graph.person;
        auto &knowsLg = graph.knowsLg;
        auto &knowsSm = graph.knowsSm;

        auto &postCmt = graph.postCmt;
        auto &cmtSubCmt = graph.cmtSubCmt;
        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        auto &postLikers = graph.postLikers;
        auto &cmtLikers = graph.cmtLikers;

        bool range_view = cfg.range_view;
        size_t graphInputBytes = (knowsLg.offset.size() + knowsSm.offset.size() +
                                  personPost.offset.size() + personCmt.offset.size() +
                                  postLikers.offset.size() + cmtLikers.offset.size()) *
                                     sizeof(uint32_t) +
                                 (knowsLg.value.size() + knowsSm.value.size() +
                                  personPost.value.size() + personCmt.value.size() +
                                  postLikers.value.size() + cmtLikers.value.size()) *
                                     sizeof(VID) +
                                 (postCmt.offset.size() + postCmt.num.size() + graph.postNum) * sizeof(VID) +
                                 (cmtSubCmt.offset.size() + cmtSubCmt.num.size() + graph.commentNum) * sizeof(VID) +
                                 graph.person.id.size() * sizeof(ID) + city.id.size() * sizeof(VID);

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;

        double comp_time_start = timestamp();
        double mem_time = 0.0;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;
        auto &personCityHost = runtime.personCityHost;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            auto &param = params[pi];

            if (!placeMap.count(param.country1) || !placeMap.count(param.country2))
            {
                printParam(pi, param);
                std::vector<Result> empty;
                printResults(empty);
                continue;
            }

            VID cn_vid1 = placeMap[param.country1];
            VID cn_vid2 = placeMap[param.country2];

            hostBuf.reset();
            hostBuf.resetCityMasks(city.id.size());
            bool knows_lg = false;
            VID start_person1, end_person1, start_person2, end_person2;
            if (range_view)
            {
                auto cityRange1 = CPU::GetRangeFromIndex(cnCity, cn_vid1);
                auto personRange1 = CPU::GetCustomRangeFromIndex(cityPerson, cityRange1.first, cityRange1.second);
                auto start_city1 = cityRange1.first;
                auto end_city1 = cityRange1.second;
                start_person1 = personRange1.first;
                end_person1 = personRange1.second;

                auto cityRange2 = CPU::GetRangeFromIndex(cnCity, cn_vid2);
                auto personRange2 = CPU::GetCustomRangeFromIndex(cityPerson, cityRange2.first, cityRange2.second);
                auto start_city2 = cityRange2.first;
                auto end_city2 = cityRange2.second;
                start_person2 = personRange2.first;
                end_person2 = personRange2.second;

                for (VID c = start_city1; c < end_city1; ++c)
                    hostBuf.cityMask1[c] = 1;
                for (VID c = start_city2; c < end_city2; ++c)
                    hostBuf.cityMask2[c] = 1;
            }
            else
            {
                std::vector<VID> cityBuf1, personBuf1;
                std::vector<VID> cityBuf2, personBuf2;

                graph.cntyCityNaive.getValue(cn_vid1, cityBuf1);
                for (VID cityVid : cityBuf1)
                {
                    hostBuf.cityMask1[cityVid] = 1;
                    graph.cityPersonNaive.getValue(cityVid, personBuf1);
                    auto [minIt, maxIt] = std::minmax_element(personBuf1.begin(), personBuf1.end());
                    start_person1 = *minIt;
                    end_person1 = *maxIt;
                }

                graph.cntyCityNaive.getValue(cn_vid2, cityBuf2);
                for (VID cityVid : cityBuf2)
                {
                    hostBuf.cityMask2[cityVid] = 1;
                    graph.cityPersonNaive.getValue(cityVid, personBuf2);
                    auto [minIt, maxIt] = std::minmax_element(personBuf2.begin(), personBuf2.end());
                    start_person2 = *minIt;
                    end_person2 = *maxIt;
                }
            }
            if (start_person1 >= end_person2)
            {
                // use knows_sm
            }
            else if (end_person1 <= start_person2)
            {
                knows_lg = true;
            }
            else
            {
                printf("Error: invalid person range: [%u, %u) , [%u, %u)\n",
                       start_person1, end_person1, start_person2, end_person2);
                return 0.0;
            }

            auto &knows = (knows_lg ? knowsLg : knowsSm);
            auto &knowsDev = (knows_lg ? gpuStage.knowsLg : gpuStage.knowsSm);
            auto &knowsSrcDev = (knows_lg ? gpuStage.knowsLgSrc : gpuStage.knowsSmSrc);

            // Traversal plan
            std::vector<OperationType> plan = {
                OperationType::Projection,
                OperationType::Filter,
                OperationType::Projection,
                OperationType::Projection,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::Projection,
                OperationType::TopK};

            size_t pairUpper = std::max<size_t>(1, static_cast<size_t>(knows.offset[end_person1] - knows.offset[start_person1]));
            size_t peak_bytes = pairUpper * (sizeof(PairScoreRecord) + sizeof(uint32_t) * 2 + sizeof(PairScoreRecord));

            std::vector<ScheduleInfo> infos(plan.size());
            // infos[0] = ScheduleInfo(graphInputBytes + pairUpper * sizeof(PairScoreRecord), OperationType::Traversal, DataComplexity::Simple);
            attachStagingProbe(infos[0], gpuStage.staging, pairUpper * sizeof(PairScoreRecord), static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pairPipe{{0, 1, 2}, peak_bytes + graphInputBytes, DataComplexity::Simple};

            attachStagingProbe(infos[3], gpuStage.staging, pairUpper * sizeof(PairScoreRecord), static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec scorePipe{{3, 4, 5}, peak_bytes + graphInputBytes, DataComplexity::Simple};

            PipelineSpec finalPipe{{6, 7}, pairUpper * sizeof(Result), DataComplexity::Complex};

            // manual tuning: prefer CPU for score computation in this query
            scorePipe.complexity = DataComplexity::Complex;

            DynamicScheduler dynSched(scheduler, plan, infos, {pairPipe, scorePipe, finalPipe});

            auto s1 = dynSched.decideNext();

            bool pairsOnDevice = false;
            bool pairsOnHost = false;
            size_t pairCount = 0;

            if (s1.backend == Backend::GPU)
            {
                if (s1.waitBeforeExecute && s1.waitFn)
                    s1.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                const uint32_t cityNum = static_cast<uint32_t>(city.id.size());
                gpuBuf.cityMask1.copyFromHost(hostBuf.cityMask1.data, cityNum, defaultStream);
                gpuBuf.cityMask2.copyFromHost(hostBuf.cityMask2.data, cityNum, defaultStream);

                uint32_t edgeNum = knowsDev.dst.size();
                GPU::Projection<uint32_t>(
                    edgeNum,
                    GPU::makeSelector([] __device__(uint32_t idx)
                                      { return idx; }),
                    gpuBuf.edgeIdx,
                    defaultStream);

                GPU::Filter<uint32_t>(
                    gpuBuf.edgeIdx,
                    GPU::makePredicate([srcArr = knowsSrcDev.data,
                                        dstArr = knowsDev.dst.data,
                                        personCity = gpuStage.personCity.data,
                                        cityMask1 = gpuBuf.cityMask1.data,
                                        cityMask2 = gpuBuf.cityMask2.data] __device__(uint32_t edgeIdx)
                                       {
                                           uint32_t src = srcArr[edgeIdx];
                                           uint32_t dst = dstArr[edgeIdx];
                                           uint32_t c1 = personCity[src];
                                           uint32_t c2 = personCity[dst];
                                           return cityMask1[c1] != 0 && cityMask2[c2] != 0; }),
                    gpuBuf.filteredIdx,
                    defaultStream);

                cudaStreamSynchronize(defaultStream);
                pairCount = gpuBuf.filteredIdx.size();
                if (pairCount > 0)
                {
                    GPU::Projection<PairScoreRecord>(
                        static_cast<uint32_t>(pairCount),
                        GPU::makeSelector([idxArr = gpuBuf.filteredIdx.data,
                                           srcArr = knowsSrcDev.data,
                                           dstArr = knowsDev.dst.data,
                                           personCity = gpuStage.personCity.data] __device__(uint32_t i)
                                          {
                                              uint32_t edgeIdx = idxArr[i];
                                              PairScoreRecord rec{};
                                              rec.person1Vid = srcArr[edgeIdx];
                                              rec.person2Vid = dstArr[edgeIdx];
                                              rec.cityVid = personCity[rec.person1Vid];
                                              rec.score = 0;
                                              return rec; }),
                        gpuBuf.inputPairs,
                        defaultStream);
                }
                pairsOnDevice = true;
            }
            else
            {
                // CPU traversal to enumerate candidate pairs
                uint32_t edge_begin = knows.offset[start_person1];
                uint32_t edge_end = knows.offset[end_person1];
                uint32_t edge_cap = edge_end > edge_begin ? edge_end - edge_begin : 0;
                std::vector<uint32_t> hostSrc(edge_cap, 0);

                // Build source array for edges in the window
                for (VID src = start_person1; src < end_person1; ++src)
                {
                    uint32_t s_begin = knows.offset[src];
                    uint32_t s_end = knows.offset[src + 1];
                    for (uint32_t eid = s_begin; eid < s_end; ++eid)
                    {
                        hostSrc[eid - edge_begin] = src;
                    }
                }

                // Projection over edge indices
                auto edgeIdx = CPU::Projection<uint32_t>(
                    edge_cap,
                    [&](uint32_t i)
                    { return edge_begin + i; });

                // Filter edges by destination city
                auto filteredIdx = CPU::Filter<uint32_t>(
                    edgeIdx,
                    [&](const uint32_t &eid)
                    {
                        uint32_t local = eid - edge_begin;
                        uint32_t src = hostSrc[local];
                        uint32_t dst = knows.value[eid];
                        uint32_t c1 = personCityHost[src];
                        uint32_t c2 = personCityHost[dst];
                        return hostBuf.cityMask1[c1] != 0 && hostBuf.cityMask2[c2] != 0;
                    });

                // Projection to PairScoreRecord
                hostBuf.pairs = CPU::Projection<PairScoreRecord>(
                    static_cast<uint32_t>(filteredIdx.size()),
                    [&](uint32_t i)
                    {
                        uint32_t eid = filteredIdx[i];
                        PairScoreRecord rec{};
                        uint32_t src = hostSrc[eid - edge_begin];
                        uint32_t dst = knows.value[eid];
                        rec.cityVid = personCityHost[src];
                        rec.person1Vid = src;
                        rec.person2Vid = dst;
                        rec.score = 0;
                        return rec;
                    });

                pairCount = hostBuf.pairs.size();
                pairsOnHost = true;
            }

            dynSched.commit(s1, pairCount * sizeof(PairScoreRecord));

            if (pairCount == 0)
            {
                printParam(pi, param);
                std::vector<Result> empty;
                printResults(empty);
                continue;
            }

            auto s_score = dynSched.decideNext();
            std::vector<PairScoreRecord> cityAgg;

            if (s_score.backend == Backend::GPU)
            {
                if (s_score.waitBeforeExecute && s_score.waitFn)
                    s_score.waitFn();

                if (!pairsOnDevice)
                {
                    gpuBuf.ensureCapacity(hostBuf.pairs.size(), defaultStream);
                    gpuBuf.inputPairs.copyFromHost(hostBuf.pairs, defaultStream);
                }

                GPU::Projection<PairScoreRecord>(
                    static_cast<uint32_t>(pairsOnDevice ? gpuBuf.inputPairs.size() : hostBuf.pairs.size()),
                    GPU::makeSelector([pairs = gpuBuf.inputPairs.data,
                                       postCmt = gpuStage.postCmt,
                                       cmtSubCmt = gpuStage.cmtSubCmt,
                                       personPostDev = gpuStage.personPost,
                                       personCmtDev = gpuStage.personCmt,
                                       postLikersDev = gpuStage.postLikers,
                                       cmtLikersDev = gpuStage.cmtLikers] __device__(uint32_t idx)
                                      {
                                          PairScoreRecord rec = pairs[idx];
                                          rec.score = computePairScoreDevice(
                                              rec.person1Vid,
                                              rec.person2Vid,
                                              personPostDev,
                                              personCmtDev,
                                              postCmt,
                                              cmtSubCmt,
                                              postLikersDev,
                                              cmtLikersDev);
                                          return rec; }),
                    gpuBuf.scoredPairs,
                    defaultStream);

                auto keySelector = [] __device__(const PairScoreRecord &p)
                {
                    return p.cityVid;
                };

                auto groups = GPU::GroupBy<VID, PairScoreRecord>(gpuBuf.scoredPairs, keySelector, defaultStream);

                auto deviceAgg = GPU::makeAggregator(
                    [personId = gpuStage.personId.data] __device__(VID cityVid, const PairScoreRecord *vals, uint32_t n)
                    {
                        PairScoreRecord best = vals[0];
                        ID bestP1Id = personId[best.person1Vid];
                        ID bestP2Id = personId[best.person2Vid];

                        for (uint32_t i = 1; i < n; ++i)
                        {
                            const auto &cand = vals[i];
                            if (cand.score != best.score)
                            {
                                if (cand.score > best.score)
                                {
                                    best = cand;
                                    bestP1Id = personId[best.person1Vid];
                                    bestP2Id = personId[best.person2Vid];
                                }
                                continue;
                            }

                            ID c1 = personId[cand.person1Vid];
                            ID c2 = personId[cand.person2Vid];
                            if (c1 < bestP1Id || (c1 == bestP1Id && c2 < bestP2Id))
                            {
                                best = cand;
                                bestP1Id = c1;
                                bestP2Id = c2;
                            }
                        }

                        PairScoreRecord out{};
                        out.cityVid = cityVid;
                        out.person1Vid = best.person1Vid;
                        out.person2Vid = best.person2Vid;
                        out.score = best.score;
                        return out;
                    });

                DeviceVector<PairScoreRecord> d_cityAgg =
                    GPU::Aggregate<VID, PairScoreRecord, PairScoreRecord>(groups, deviceAgg, defaultStream);

                d_cityAgg.copyToHost(cityAgg, defaultStream);
                cudaStreamSynchronize(defaultStream);

                d_cityAgg.free(defaultStream);
                groups.free(defaultStream);
            }
            else
            {
                if (!pairsOnHost)
                {
                    hostBuf.pairs.resize(pairCount);
                    gpuBuf.inputPairs.copyToHost(hostBuf.pairs, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                    pairsOnHost = true;
                }

                auto scored = CPU::Projection<PairScoreRecord>(
                    static_cast<uint32_t>(hostBuf.pairs.size()),
                    [&](uint32_t idx)
                    {
                        const auto &rec = hostBuf.pairs[idx];
                        PairScoreRecord out = rec;
                        out.score = computePairScoreCPU(
                            rec.person1Vid, rec.person2Vid,
                            personPost, personCmt,
                            postCmt, cmtSubCmt,
                            postLikers, cmtLikers);
                        return out;
                    });

                auto groups = CPU::GroupBy<VID, PairScoreRecord, std::hash<VID>>(
                    scored,
                    [](const PairScoreRecord &p)
                    { return p.cityVid; });

                cityAgg = CPU::Aggregate<decltype(groups), PairScoreRecord>(
                    groups,
                    [&](const VID &cityVid, const std::vector<PairScoreRecord> &bucket)
                    {
                        PairScoreRecord best = bucket.front();
                        for (size_t i = 1; i < bucket.size(); ++i)
                        {
                            if (isBetterPair(bucket[i], best, person.id))
                                best = bucket[i];
                        }
                        PairScoreRecord out{};
                        out.cityVid = cityVid;
                        out.person1Vid = best.person1Vid;
                        out.person2Vid = best.person2Vid;
                        out.score = best.score;
                        return out;
                    });
            }

            dynSched.commit(s_score, cityAgg.size() * sizeof(PairScoreRecord));

            auto s_proj = dynSched.decideNext();
            hostBuf.projected.clear();
            hostBuf.projected.reserve(cityAgg.size());
            for (const auto &agg : cityAgg)
            {
                ID p1 = person.id[agg.person1Vid];
                ID p2 = person.id[agg.person2Vid];
                LongString cname = city.name.getStr(agg.cityVid);
                hostBuf.projected.push_back(Result{p1, p2, cname, agg.score});
            }

            std::vector<Result> results = CPU::TopK<Result>(hostBuf.projected, LIMIT);

            dynSched.commit(s_proj, results.size() * sizeof(Result));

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
} // namespace BI14
