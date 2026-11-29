#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI13
{
    using namespace BI;

    // Param - country:STRING|endDate:DATE
    struct Param
    {
        LongString country;
        Date endDate;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-13" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString country = fields[0];
            Date endDate = parseDate(fields[1]);
            params.emplace_back(Param{country, endDate});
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
        printf("%d-Parameter: %s %s\n", pi, param.country.c_str(), formatDate(param.endDate).c_str());
    }
}

/* Main function */
namespace BI13
{
    static const int LIMIT = 100;

    struct Result
    {
        ID zombieID;
        uint32_t zombieLikeCount;
        uint32_t totalLikeCount;
        float zombieScore; // Determined as zombieLikeCount / totalLikeCount

        /* operator< for sorting by
         * zombieScore ↓
         * zombieID ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (zombieScore != other.zombieScore)
                return zombieScore > other.zombieScore;
            else
                return zombieID < other.zombieID;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            float rounded = round(result.zombieScore * 100000) / 100000;
            printf("\t%lu,%u,%u,%.5f\n", result.zombieID, result.zombieLikeCount, result.totalLikeCount, rounded);
        }
        printf("\n");
    }

    /* BI13: Zombies in a country
     * description:
     * Find zombies within the given $country, and return their zombie scores.
     * A zombie is a Person created before the given $endDate,
     * which has created an average of [0, 1) Messages per month, during
     * the time range between profile's creationDate and the given $endDate.
     * The number of months spans the time range from the creationDate of the profile
     * to the $endDate with partial months on both end counting as one month
     * (e.g. a creationDate of Jan 31 and an $endDate of Mar 1 result in 3 months).
     *
     * For each zombie, calculate the following:
     *  • zombieLikeCount: the number of likes received from other zombies.
     *  • totalLikeCount: the total number of likes received.
     *  • zombieScore: zombieLikeCount / totalLikeCount.
     *      If the value of totalLikeCount is 0, the zombieScore of the zombie should be 0.0.
     *
     * For both zombieLikeCount and totalLikeCount,
     * only consider likes received from profiles that were created before the given $endDate.
     */

}

namespace BI13
{
    using namespace BI;
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;

    // One like event, projected to (targetPerson, isZombieLiker)
    struct LikeRow
    {
        VID personVid;         // zombie who owns the liked message
        uint8_t isZombieLiker; // 1 if liker is zombie in the same country, 0 otherwise
    };

    // Aggregated likes per person
    struct ZombieAgg
    {
        VID personVid;
        uint32_t zombieLikeCount;
        uint32_t totalLikeCount;
    };

    // Helper for building msg -> owner mapping
    struct MsgOwner
    {
        VID msgVid;
        VID personVid;
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> personPost;
        DeviceEdgeCSR<VID> personCmt;
        DeviceEdgeCSR<VID> postLikers;
        DeviceEdgeCSR<VID> cmtLikers;
        DeviceVector<DateTime> postCreation;
        DeviceVector<DateTime> cmtCreation;
        DeviceVector<DateTime> personCreation;
        DeviceVector<ID> personIds;

        GPU::StagingHandle staging;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &personPostHost = graph.personPost;
            const auto &personCmtHost = graph.personCmt;
            const auto &postLikersHost = graph.postLikers;
            const auto &cmtLikersHost = graph.cmtLikers;
            const auto &postHost = graph.post;
            const auto &commentHost = graph.comment;
            const auto &personHost = graph.person;

            size_t stagedBytes =
                personPostHost.offset.size() * sizeof(uint32_t) + personPostHost.value.size() * sizeof(VID) +
                personCmtHost.offset.size() * sizeof(uint32_t) + personCmtHost.value.size() * sizeof(VID) +
                postLikersHost.offset.size() * sizeof(uint32_t) + postLikersHost.value.size() * sizeof(VID) +
                cmtLikersHost.offset.size() * sizeof(uint32_t) + cmtLikersHost.value.size() * sizeof(VID) +
                postHost.creationDate.size() * sizeof(DateTime) +
                commentHost.creationDate.size() * sizeof(DateTime) +
                personHost.creationDate.size() * sizeof(DateTime) +
                personHost.id.size() * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            personCmt.copyFromHost(personCmtHost.offset, personCmtHost.value, stageStream);
            postLikers.copyFromHost(postLikersHost.offset, postLikersHost.value, stageStream);
            cmtLikers.copyFromHost(cmtLikersHost.offset, cmtLikersHost.value, stageStream);

            postCreation.copyFromHost(postHost.creationDate, stageStream);
            cmtCreation.copyFromHost(commentHost.creationDate, stageStream);
            personCreation.copyFromHost(personHost.creationDate, stageStream);
            personIds.copyFromHost(personHost.id, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            personPost.free(stream);
            personCmt.free(stream);
            postLikers.free(stream);
            cmtLikers.free(stream);
            postCreation.free(stream);
            cmtCreation.free(stream);
            personCreation.free(stream);
            personIds.free(stream);
            staging.release(stream);
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<uint8_t> personMask;
        DeviceVector<VID> postOwner;
        DeviceVector<VID> cmtOwner;
        DeviceVector<uint32_t> postCounts;
        DeviceVector<uint32_t> cmtCounts;
        DeviceVector<uint32_t> zombieLikes;
        DeviceVector<uint32_t> totalLikes;

        void release(cudaStream_t stream = 0)
        {
            personMask.free(stream);
            postOwner.free(stream);
            cmtOwner.free(stream);
            postCounts.free(stream);
            cmtCounts.free(stream);
            zombieLikes.free(stream);
            totalLikes.free(stream);
        }
    };

    constexpr VID INVALID_VID = static_cast<VID>(-1);

    static inline void buildZombieMaskFromCounts(const Graph &graph, VID start_person, VID end_person,
                                                 DateTime endDate,
                                                 const std::vector<uint32_t> &postMsgCnt,
                                                 const std::vector<uint32_t> &cmtMsgCnt,
                                                 std::vector<uint32_t> &msgCnt,
                                                 std::vector<uint32_t> &months,
                                                 std::vector<uint8_t> &createdBeforeEnd,
                                                 std::vector<uint8_t> &personFilter,
                                                 std::vector<VID> &zombies)
    {
        using namespace GLAP::CPU;
        const auto &person = graph.person;
        const uint32_t person_num = static_cast<uint32_t>(end_person - start_person);

        msgCnt.resize(person_num);
        for (uint32_t i = 0; i < person_num; ++i)
        {
            msgCnt[i] = postMsgCnt[i] + cmtMsgCnt[i];
        }

        months.resize(person_num);
        createdBeforeEnd.resize(person_num);
        personFilter.assign(person_num, 0);
        zombies.clear();
        zombies.reserve(person_num);

        const uint32_t end_year = year(endDate);
        const uint32_t end_month = month(endDate);

        for (uint32_t idx = 0; idx < person_num; ++idx)
        {
            VID per_vid = start_person + idx;
            DateTime p_date = person.creationDate[per_vid];
            bool before = p_date < endDate;
            createdBeforeEnd[idx] = before ? 1 : 0;
            if (before)
            {
                uint32_t p_year = year(p_date);
                uint32_t p_month = month(p_date);
                months[idx] = (end_year - p_year) * 12 + (end_month - p_month) + 1;
            }
            else
            {
                months[idx] = 0;
            }

            if (before && msgCnt[idx] < months[idx])
            {
                personFilter[idx] = 1;
                zombies.push_back(per_vid);
            }
        }
    }

    static inline void computeZombieMaskCPU(const Graph &graph, VID start_person, VID end_person,
                                            DateTime endDate,
                                            std::vector<uint32_t> &postMsgCnt,
                                            std::vector<uint32_t> &cmtMsgCnt,
                                            std::vector<uint32_t> &msgCnt,
                                            std::vector<uint32_t> &months,
                                            std::vector<uint8_t> &createdBeforeEnd,
                                            std::vector<uint8_t> &personFilter,
                                            std::vector<VID> &zombies)
    {
        const auto &personPost = graph.personPost;
        const auto &personCmt = graph.personCmt;

        postMsgCnt = CPU::TraversalCount(
            personPost,
            static_cast<uint32_t>(start_person),
            static_cast<uint32_t>(end_person),
            [](VID)
            { return true; },
            [&](VID msg_vid)
            { return graph.post.creationDate[msg_vid] < endDate; },
            personPost.value.size());

        cmtMsgCnt = CPU::TraversalCount(
            personCmt,
            static_cast<uint32_t>(start_person),
            static_cast<uint32_t>(end_person),
            [](VID)
            { return true; },
            [&](VID cmt_vid)
            { return graph.comment.creationDate[cmt_vid] < endDate; },
            personCmt.value.size());
    }

    static inline void buildOwnerMappingCPU(const BI::EdgePack &personMsg,
                                            VID start_person, VID end_person,
                                            const std::vector<uint8_t> &personFilter,
                                            std::vector<VID> &ownerOut, VID msgNum)
    {
        using namespace GLAP::CPU;
        std::fill(ownerOut.begin(), ownerOut.end(), INVALID_VID);

        auto owners = CPU::TraversalEdges(
            personMsg,
            static_cast<uint32_t>(start_person),
            static_cast<uint32_t>(end_person),
            [&](VID per_vid)
            {
                return personFilter[static_cast<uint32_t>(per_vid - start_person)] != 0;
            },
            [](VID)
            {
                return true;
            },
            [](VID per_vid, VID msg_vid)
            {
                return MsgOwner{msg_vid, per_vid};
            },
            personMsg.value.size());

        for (const auto &mo : owners)
        {
            if (mo.msgVid < msgNum)
                ownerOut[mo.msgVid] = mo.personVid;
        }
    }

    static inline void buildOwnerMappingGPU(const GPUPipelineContext &ctx,
                                            GPUReusableBuffers &bufs,
                                            VID start_person,
                                            VID end_person,
                                            const std::vector<uint8_t> &personFilter,
                                            uint32_t postNum,
                                            uint32_t cmtNum,
                                            std::vector<VID> &postOwnerHost,
                                            std::vector<VID> &cmtOwnerHost,
                                            StreamExecutor &streams,
                                            bool copyToHost = true)
    {
        const uint32_t person_num = static_cast<uint32_t>(end_person - start_person);
        if (person_num == 0)
            return;

        auto defaultHandle = streams.at(0);
        auto postHandle = streams.next();
        auto cmtHandle = streams.next();
        auto defaultStream = defaultHandle.stream;
        auto postStream = postHandle.stream;
        auto cmtStream = cmtHandle.stream;

        bufs.personMask.copyFromHost(personFilter, defaultStream);
        auto maskReady = streams.record_event(defaultHandle);
        streams.wait_on(postHandle, maskReady);
        streams.wait_on(cmtHandle, maskReady);

        bufs.postOwner.allocate(postNum, postStream);
        bufs.cmtOwner.allocate(cmtNum, cmtStream);
        cudaMemsetAsync(bufs.postOwner.data, 0xFF, postNum * sizeof(VID), postStream);
        cudaMemsetAsync(bufs.cmtOwner.data, 0xFF, cmtNum * sizeof(VID), cmtStream);

        auto srcFilter = [mask = bufs.personMask.data] __device__(uint32_t local_src)
        { return mask[local_src] != 0; };
        auto dstFilter = [] __device__(VID)
        { return true; };

        auto postProcess = [owners = bufs.postOwner.data, start_person] __device__(uint32_t local_src, VID msg_vid)
        { owners[msg_vid] = start_person + local_src; };
        GPU::TraversalEdges<VID>(
            ctx.personPost,
            static_cast<uint32_t>(start_person),
            person_num,
            0u,
            ctx.personPost.dst.size(),
            srcFilter,
            dstFilter,
            postProcess,
            postStream);

        auto cmtProcess = [owners = bufs.cmtOwner.data, start_person] __device__(uint32_t local_src, VID msg_vid)
        { owners[msg_vid] = start_person + local_src; };
        GPU::TraversalEdges<VID>(
            ctx.personCmt,
            static_cast<uint32_t>(start_person),
            person_num,
            0u,
            ctx.personCmt.dst.size(),
            srcFilter,
            dstFilter,
            cmtProcess,
            cmtStream);

        auto postReady = streams.record_event(postHandle);
        auto cmtReady = streams.record_event(cmtHandle);
        streams.wait_on(defaultHandle, postReady);
        streams.wait_on(defaultHandle, cmtReady);

        if (copyToHost)
        {
            bufs.postOwner.copyToHost(postOwnerHost, defaultStream);
            bufs.cmtOwner.copyToHost(cmtOwnerHost, defaultStream);
            cudaStreamSynchronize(defaultStream);
        }
    }

    static inline void buildLikeRowsCPU(const Graph &graph,
                                        VID start_person,
                                        VID end_person,
                                        DateTime endDate,
                                        const std::vector<uint8_t> &personFilter,
                                        const std::vector<VID> &postOwner,
                                        const std::vector<VID> &cmtOwner,
                                        std::vector<LikeRow> &likeRows)
    {
        using namespace GLAP::CPU;

        const auto &postLikers = graph.postLikers;
        const auto &cmtLikers = graph.cmtLikers;
        const auto &person = graph.person;

        const uint32_t postNum = static_cast<uint32_t>(postOwner.size());
        const uint32_t cmtNum = static_cast<uint32_t>(cmtOwner.size());

        likeRows.clear();
        likeRows.reserve(postLikers.value.size() + cmtLikers.value.size());

        auto isZombieLiker = [&](VID liker_vid) -> uint8_t
        {
            if (liker_vid < start_person || liker_vid >= end_person)
                return 0;
            uint32_t idx = static_cast<uint32_t>(liker_vid - start_person);
            return personFilter[idx] ? 1 : 0;
        };

        {
            auto rows = CPU::TraversalEdges(
                postLikers,
                0u,
                postNum,
                [&](VID msg_vid)
                {
                    return postOwner[msg_vid] != INVALID_VID;
                },
                [&](VID liker_vid)
                {
                    return person.creationDate[liker_vid] < endDate;
                },
                [&](VID msg_vid, VID liker_vid)
                {
                    VID owner = postOwner[msg_vid];
                    return LikeRow{owner, isZombieLiker(liker_vid)};
                },
                postLikers.value.size());
            likeRows.insert(likeRows.end(), rows.begin(), rows.end());
        }

        {
            auto rows = CPU::TraversalEdges(
                cmtLikers,
                0u,
                cmtNum,
                [&](VID cmt_vid)
                {
                    return cmtOwner[cmt_vid] != INVALID_VID;
                },
                [&](VID liker_vid)
                {
                    return person.creationDate[liker_vid] < endDate;
                },
                [&](VID cmt_vid, VID liker_vid)
                {
                    VID owner = cmtOwner[cmt_vid];
                    return LikeRow{owner, isZombieLiker(liker_vid)};
                },
                cmtLikers.value.size());
            likeRows.insert(likeRows.end(), rows.begin(), rows.end());
        }
    }

    static inline void aggregateLikesCPU_op(const Graph &graph,
                                            VID start_person,
                                            VID end_person,
                                            DateTime endDate,
                                            const std::vector<uint8_t> &personFilter,
                                            const std::vector<VID> &postOwner,
                                            const std::vector<VID> &cmtOwner,
                                            std::vector<LikeRow> &likeRows,
                                            std::vector<uint32_t> &zombieLikeCount,
                                            std::vector<uint32_t> &totalLikeCount,
                                            std::vector<ZombieAgg> &aggResults)
    {
        buildLikeRowsCPU(graph, start_person, end_person, endDate, personFilter, postOwner, cmtOwner, likeRows);

        const uint32_t person_num = static_cast<uint32_t>(end_person - start_person);
        zombieLikeCount.assign(person_num, 0);
        totalLikeCount.assign(person_num, 0);

        for (const auto &lr : likeRows)
        {
            uint32_t idx = static_cast<uint32_t>(lr.personVid - start_person);
            totalLikeCount[idx] += 1u;
            zombieLikeCount[idx] += lr.isZombieLiker;
        }

        aggResults.clear();
        aggResults.reserve(person_num);
        for (uint32_t i = 0; i < person_num; ++i)
        {
            if (personFilter[i] == 0)
                continue;
            VID per_vid = start_person + i;
            aggResults.push_back(ZombieAgg{per_vid, zombieLikeCount[i], totalLikeCount[i]});
        }
    }

    static inline void aggregateLikesGPU_op(const GPUPipelineContext &ctx,
                                            GPUReusableBuffers &bufs,
                                            VID start_person,
                                            VID end_person,
                                            DateTime endDate,
                                            const std::vector<uint8_t> &personFilter,
                                            const std::vector<VID> &postOwnerHost,
                                            const std::vector<VID> &cmtOwnerHost,
                                            std::vector<uint32_t> &zombieLikeCount,
                                            std::vector<uint32_t> &totalLikeCount,
                                            std::vector<ZombieAgg> &aggResults,
                                            cudaStream_t stream,
                                            bool reuseDeviceMask = false,
                                            bool reuseDeviceOwners = false)
    {
        const uint32_t person_num = static_cast<uint32_t>(end_person - start_person);
        if (person_num == 0)
        {
            aggResults.clear();
            return;
        }

        // Upload per-query masks and owners only if not already resident
        if (!reuseDeviceMask)
        {
            bufs.personMask.copyFromHost(personFilter, stream);
        }
        if (!reuseDeviceOwners)
        {
            bufs.postOwner.copyFromHost(postOwnerHost, stream);
            bufs.cmtOwner.copyFromHost(cmtOwnerHost, stream);
        }

        bufs.zombieLikes.allocate(person_num, stream);
        bufs.totalLikes.allocate(person_num, stream);
        cudaMemsetAsync(bufs.zombieLikes.data, 0, person_num * sizeof(uint32_t), stream);
        cudaMemsetAsync(bufs.totalLikes.data, 0, person_num * sizeof(uint32_t), stream);

        // Posts
        {
            auto srcFilter = [owners = bufs.postOwner.data] __device__(uint32_t local_src)
            {
                return owners[local_src] != INVALID_VID;
            };

            auto dstFilter = [creations = ctx.personCreation.data, endDate] __device__(VID liker_vid)
            {
                return creations[liker_vid] < endDate;
            };

            auto process = [owners = bufs.postOwner.data,
                            zMask = bufs.personMask.data,
                            start_person,
                            end_person,
                            zLikes = bufs.zombieLikes.data,
                            tLikes = bufs.totalLikes.data] __device__(uint32_t local_src, VID liker_vid)
            {
                VID owner = owners[local_src];
                if (owner < start_person || owner >= end_person)
                    return;
                uint32_t ownerLocal = static_cast<uint32_t>(owner - start_person);
                atomicAdd(tLikes + ownerLocal, 1u);
                if (liker_vid >= start_person && liker_vid < end_person)
                {
                    uint32_t likerLocal = static_cast<uint32_t>(liker_vid - start_person);
                    if (zMask[likerLocal])
                        atomicAdd(zLikes + ownerLocal, 1u);
                }
            };

            GPU::TraversalEdges<VID>(
                ctx.postLikers,
                0u,
                ctx.postLikers.numVertices(),
                0u,
                ctx.postLikers.dst.size(),
                srcFilter,
                dstFilter,
                process,
                stream);
        }

        // Comments
        {
            auto srcFilter = [owners = bufs.cmtOwner.data] __device__(uint32_t local_src)
            {
                return owners[local_src] != INVALID_VID;
            };

            auto dstFilter = [creations = ctx.personCreation.data, endDate] __device__(VID liker_vid)
            {
                return creations[liker_vid] < endDate;
            };

            auto process = [owners = bufs.cmtOwner.data,
                            zMask = bufs.personMask.data,
                            start_person,
                            end_person,
                            zLikes = bufs.zombieLikes.data,
                            tLikes = bufs.totalLikes.data] __device__(uint32_t local_src, VID liker_vid)
            {
                VID owner = owners[local_src];
                if (owner < start_person || owner >= end_person)
                    return;
                uint32_t ownerLocal = static_cast<uint32_t>(owner - start_person);
                atomicAdd(tLikes + ownerLocal, 1u);
                if (liker_vid >= start_person && liker_vid < end_person)
                {
                    uint32_t likerLocal = static_cast<uint32_t>(liker_vid - start_person);
                    if (zMask[likerLocal])
                        atomicAdd(zLikes + ownerLocal, 1u);
                }
            };

            GPU::TraversalEdges<VID>(
                ctx.cmtLikers,
                0u,
                ctx.cmtLikers.numVertices(),
                0u,
                ctx.cmtLikers.dst.size(),
                srcFilter,
                dstFilter,
                process,
                stream);
        }

        // D2H
        bufs.zombieLikes.copyToHost(zombieLikeCount, stream);
        bufs.totalLikes.copyToHost(totalLikeCount, stream);
        cudaStreamSynchronize(stream);

        aggResults.clear();
        aggResults.reserve(person_num);
        for (uint32_t i = 0; i < person_num; ++i)
        {
            if (personFilter[i] == 0)
                continue;
            VID per_vid = start_person + i;
            aggResults.push_back(ZombieAgg{per_vid, zombieLikeCount[i], totalLikeCount[i]});
        }
    }

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBufs;
        std::vector<uint32_t> postMsgCnt;
        std::vector<uint32_t> cmtMsgCnt;
        std::vector<uint32_t> msgCnt;
        std::vector<uint32_t> months;
        std::vector<uint8_t> createdBeforeEnd;
        std::vector<uint8_t> personFilter;
        std::vector<VID> zombies;
        std::vector<VID> postOwner;
        std::vector<VID> cmtOwner;
        std::vector<LikeRow> likeRows;
        std::vector<uint32_t> zombieLikeCount;
        std::vector<uint32_t> totalLikeCount;
        std::vector<ZombieAgg> aggResults;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto &postLikers = graph.postLikers;
        auto &cmtLikers = graph.cmtLikers;
        const uint32_t postNum = static_cast<uint32_t>(graph.post.creationDate.size());
        const uint32_t cmtNum = static_cast<uint32_t>(graph.comment.creationDate.size());

        if (cfg.pool_optimization)
        {
            const size_t max_likes = static_cast<size_t>(postLikers.value.size() + cmtLikers.value.size());
            size_t coarse_in = max_likes * sizeof(LikeRow);
            size_t coarse_peak = coarse_in + max_likes * (sizeof(uint32_t) * 2 + sizeof(ZombieAgg));
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(coarse_peak, coarse_in);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : runtime.streams->at(0).stream;
        runtime.gpuStage.launch(graph, stageStream);
        runtime.postOwner.assign(postNum, INVALID_VID);
        runtime.cmtOwner.assign(cmtNum, INVALID_VID);
    }

    inline void releaseRuntime(Runtime &runtime)
    {
        if (runtime.streams == nullptr)
        {
            return;
        }

        auto defaultStream = runtime.streams->at(0).stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultStream;
        cudaStreamSynchronize(stageStream);
        runtime.gpuBufs.release(defaultStream);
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

        auto &placeMap = graph.placeMap;
        auto &cnCity = graph.cntyCity;
        auto &cityPerson = graph.cityPerson;

        auto &person = graph.person;
        auto &post = graph.post;
        auto &comment = graph.comment;
        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        // auto &postLikers = graph.postLikers;
        // auto &cmtLikers = graph.cmtLikers;

        const uint32_t postNum = static_cast<uint32_t>(post.creationDate.size());
        const uint32_t cmtNum = static_cast<uint32_t>(comment.creationDate.size());

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;

        double comp_time_start = timestamp();
        double mem_time = 0.0;
        auto &postMsgCnt = runtime.postMsgCnt;
        auto &cmtMsgCnt = runtime.cmtMsgCnt;
        auto &msgCnt = runtime.msgCnt;
        auto &months = runtime.months;
        auto &createdBeforeEnd = runtime.createdBeforeEnd;
        auto &personFilter = runtime.personFilter;
        auto &zombies = runtime.zombies;
        auto &postOwner = runtime.postOwner;
        auto &cmtOwner = runtime.cmtOwner;
        auto &likeRows = runtime.likeRows;
        auto &zombieLikeCount = runtime.zombieLikeCount;
        auto &totalLikeCount = runtime.totalLikeCount;
        auto &aggResults = runtime.aggResults;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBufs = runtime.gpuBufs;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];

            auto cn_vid = placeMap.at(param.country);
            auto endDate = param.endDate;

            VID start_city = cnCity.offset[cn_vid];
            VID end_city = cnCity.offset[cn_vid + 1];
            VID start_person = cityPerson.offset[start_city];
            VID end_person = cityPerson.offset[end_city];

            uint32_t person_num = static_cast<uint32_t>(end_person - start_person);
            if (person_num == 0)
            {
                printParam(pi, param);
                std::vector<Result> empty;
                printResults(empty);
                continue;
            }

            const size_t stage1_peak = static_cast<size_t>(person_num) * (sizeof(uint32_t) * 4 + sizeof(uint8_t) * 2);
            const size_t stage2_peak = (postNum + cmtNum) * (sizeof(VID) + sizeof(uint8_t)) + static_cast<size_t>(person_num) * (sizeof(uint32_t) * 2);
            const size_t stage2_in = (postNum + cmtNum) * sizeof(VID) + static_cast<size_t>(person_num) * sizeof(uint8_t);
            const size_t stage3_peak = static_cast<size_t>(person_num) * sizeof(Result);

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::Aggregate,
                OperationType::Filter,
                OperationType::Traversal,
                OperationType::Aggregate,
                OperationType::Projection,
                OperationType::TopK};

            PipelineSpec stageA{{0, 1, 2}, stage1_peak, DataComplexity::Simple};
            PipelineSpec stageB{{3, 4}, stage2_peak, DataComplexity::Simple};
            PipelineSpec stageC{{5, 6}, stage3_peak, DataComplexity::Complex};

            std::vector<ScheduleInfo> infos(plan.size());
            attachStagingProbe(infos[0], gpuStage.staging, stage2_in, static_cast<double>(cfg.copy_speed), defaultStream);
            attachStagingProbe(infos[3], gpuStage.staging, stage2_in, static_cast<double>(cfg.copy_speed), defaultStream);
            infos[5] = infos[3];

            const size_t person_range = static_cast<size_t>(person_num);
            const size_t post_edges =
                static_cast<size_t>(graph.personPost.offset[start_person + person_num] - graph.personPost.offset[start_person]);
            const size_t cmt_edges =
                static_cast<size_t>(graph.personCmt.offset[start_person + person_num] - graph.personCmt.offset[start_person]);
            const size_t stage_a_edges = post_edges > cmt_edges ? post_edges : cmt_edges;

            const size_t post_like_edges = static_cast<size_t>(graph.postLikers.value.size());
            const size_t cmt_like_edges = static_cast<size_t>(graph.cmtLikers.value.size());
            const double post_r = postNum > 0 ? static_cast<double>(post_like_edges) / static_cast<double>(postNum) : 0.0;
            const double cmt_r = cmtNum > 0 ? static_cast<double>(cmt_like_edges) / static_cast<double>(cmtNum) : 0.0;
            size_t like_src = static_cast<size_t>(postNum);
            size_t like_edges = post_like_edges;
            if (cmt_r > post_r)
            {
                like_src = static_cast<size_t>(cmtNum);
                like_edges = cmt_like_edges;
            }
            infos[0].src = person_range;
            infos[0].edges = stage_a_edges;
            infos[0].atomic_process = true;
            infos[3].src = like_src;
            infos[3].edges = like_edges;
            infos[3].atomic_process = true;

            DynamicScheduler dynSched(scheduler, plan, infos, {stageA, stageB, stageC});

            // Stage A: zombie detection + owner mapping
            auto sA = dynSched.decideNext();
            std::fill(postOwner.begin(), postOwner.end(), INVALID_VID);
            std::fill(cmtOwner.begin(), cmtOwner.end(), INVALID_VID);
            bool ownersOnDevice = false;
            bool maskOnDevice = false;

            if (sA.backend == Backend::GPU)
            {
                if (sA.waitBeforeExecute && sA.waitFn)
                    sA.waitFn();

                auto defaultHandle = streams.at(0);
                auto postHandle = streams.next();
                auto cmtHandle = streams.next();
                auto postStream = postHandle.stream;
                auto cmtStream = cmtHandle.stream;

                streams.wait_on(postHandle, gpuStage.staging.readyEvent);
                streams.wait_on(cmtHandle, gpuStage.staging.readyEvent);

                gpuBufs.postCounts.allocate(person_num, postStream);
                gpuBufs.cmtCounts.allocate(person_num, cmtStream);
                cudaMemsetAsync(gpuBufs.postCounts.data, 0, person_num * sizeof(uint32_t), postStream);
                cudaMemsetAsync(gpuBufs.cmtCounts.data, 0, person_num * sizeof(uint32_t), cmtStream);

                auto postDstFilter = [dates = gpuStage.postCreation.data, endDate] __device__(VID msg_vid)
                { return dates[msg_vid] < endDate; };
                auto postProcess = [cnt = gpuBufs.postCounts.data] __device__(uint32_t local_src, VID)
                { atomicAdd(cnt + local_src, 1u); };

                GPU::TraversalEdges<VID>(
                    gpuStage.personPost,
                    static_cast<uint32_t>(start_person),
                    static_cast<uint32_t>(person_num),
                    0u,
                    gpuStage.personPost.dst.size(),
                    GPU::NullFilter{},
                    postDstFilter,
                    postProcess,
                    postStream);

                auto cmtDstFilter = [dates = gpuStage.cmtCreation.data, endDate] __device__(VID cmt_vid)
                { return dates[cmt_vid] < endDate; };
                auto cmtProcess = [cnt = gpuBufs.cmtCounts.data] __device__(uint32_t local_src, VID)
                { atomicAdd(cnt + local_src, 1u); };

                GPU::TraversalEdges<VID>(
                    gpuStage.personCmt,
                    static_cast<uint32_t>(start_person),
                    static_cast<uint32_t>(person_num),
                    0u,
                    gpuStage.personCmt.dst.size(),
                    GPU::NullFilter{},
                    cmtDstFilter,
                    cmtProcess,
                    cmtStream);

                auto postReady = streams.record_event(postHandle);
                auto cmtReady = streams.record_event(cmtHandle);
                streams.wait_on(defaultHandle, postReady);
                streams.wait_on(defaultHandle, cmtReady);

                gpuBufs.postCounts.copyToHost(postMsgCnt, defaultStream);
                gpuBufs.cmtCounts.copyToHost(cmtMsgCnt, defaultStream);
                cudaStreamSynchronize(defaultStream);

                buildZombieMaskFromCounts(graph, start_person, end_person, endDate, postMsgCnt, cmtMsgCnt,
                                          msgCnt, months, createdBeforeEnd, personFilter, zombies);

                buildOwnerMappingGPU(gpuStage, gpuBufs, start_person, end_person, personFilter,
                                     postNum, cmtNum, postOwner, cmtOwner, streams, false);

                ownersOnDevice = true;
                maskOnDevice = true; // mask already uploaded for owner mapping
            }
            else
            {
                computeZombieMaskCPU(graph, start_person, end_person, endDate,
                                     postMsgCnt, cmtMsgCnt, msgCnt, months, createdBeforeEnd,
                                     personFilter, zombies);

                buildZombieMaskFromCounts(graph, start_person, end_person, endDate, postMsgCnt, cmtMsgCnt,
                                          msgCnt, months, createdBeforeEnd, personFilter, zombies);

                buildOwnerMappingCPU(personPost, start_person, end_person, personFilter, postOwner, postNum);
                buildOwnerMappingCPU(personCmt, start_person, end_person, personFilter, cmtOwner, cmtNum);
            }

            dynSched.commit(sA, zombies.size() * sizeof(VID));

            if (zombies.empty())
            {
                printParam(pi, param);
                std::vector<Result> empty;
                printResults(empty);
                continue;
            }

            // Stage B: aggregate likes per zombie
            auto sB = dynSched.decideNext();
            aggResults.clear();

            // If Stage B runs on CPU but owners are only on device, bring them back
            if (sB.backend == Backend::CPU && ownersOnDevice)
            {
                gpuBufs.postOwner.copyToHost(postOwner, defaultStream);
                gpuBufs.cmtOwner.copyToHost(cmtOwner, defaultStream);
                cudaStreamSynchronize(defaultStream);
                ownersOnDevice = false;
            }

            if (sB.backend == Backend::GPU)
            {
                if (sB.waitBeforeExecute && sB.waitFn)
                    sB.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);

                aggregateLikesGPU_op(gpuStage,
                                     gpuBufs,
                                     start_person,
                                     end_person,
                                     endDate,
                                     personFilter,
                                     postOwner,
                                     cmtOwner,
                                     zombieLikeCount,
                                     totalLikeCount,
                                     aggResults,
                                     defaultStream,
                                     maskOnDevice,
                                     ownersOnDevice);
            }
            else
            {
                aggregateLikesCPU_op(graph,
                                     start_person,
                                     end_person,
                                     endDate,
                                     personFilter,
                                     postOwner,
                                     cmtOwner,
                                     likeRows,
                                     zombieLikeCount,
                                     totalLikeCount,
                                     aggResults);
            }

            dynSched.commit(sB, aggResults.size() * sizeof(ZombieAgg));

            // Stage C: projection + TopK (CPU preferred)
            auto sC = dynSched.decideNext();

            std::vector<Result> topResults;
            {
                auto projected = CPU::Projection<Result>(
                    static_cast<uint32_t>(aggResults.size()),
                    [&](uint32_t i) -> Result
                    {
                        const auto &agg = aggResults[i];
                        ID zombieID = person.id[agg.personVid];

                        float zombieScore = (agg.totalLikeCount != 0)
                                                ? static_cast<float>(agg.zombieLikeCount) /
                                                      static_cast<float>(agg.totalLikeCount)
                                                : 0.0f;

                        return Result{
                            zombieID,
                            agg.zombieLikeCount,
                            agg.totalLikeCount,
                            zombieScore};
                    });

                topResults = CPU::TopK<Result>(projected, LIMIT);
            }

            dynSched.commit(sC, topResults.size() * sizeof(Result));

            printParam(pi, param);
            printResults(topResults);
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
} // namespace BI13
