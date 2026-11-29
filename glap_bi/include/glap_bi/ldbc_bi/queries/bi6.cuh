#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI6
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
        std::string csv_name = "bi-6" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            LongString tag = fields[0];
            params.push_back(Param{tag});
            return true;
        };
        if (!BI::readCSVFile(filename, processLine, 1))
        {
            printf("Error: failed to parse parameters\n");
            return false;
        }
#ifdef DEBUG_PRINT_PARAMS
        printf("Number of [params]: %lu\n", params.size());
#endif
        return true;
    }

    inline void printParam(uint32_t pi, const Param &param)
    {
        printf("%d-Parameter: %s\n", pi, param.tag.c_str());
    }
}

/* Main function */
namespace BI6
{
    static const int LIMIT = 100;

    struct Result
    {
        ID personId;
        uint32_t authorityScore;

        /* operator< for sorting by
         * authorityScore ↓
         * person.id ↑
         */
        __host__ __device__ bool operator<(const Result &other) const
        {
            if (authorityScore != other.authorityScore)
                return authorityScore > other.authorityScore;
            else
                return personId < other.personId;
        }
    };

    // Print the results in the vector
    inline void printResults(const std::vector<Result> &vec)
    {
        for (const auto &result : vec)
        {
            printf("\t%lu,%u\n", result.personId, result.authorityScore);
        }
        printf("\n");
    }

    // Precomputation
    static std::vector<uint32_t> popularityScoreVec;

    void precompute(BI::Graph &graph)
    {
        popularityScoreVec.assign(graph.personNum, 0u);

        // likes per post/comment (count how many persons liked each msg)
        const auto &likesPost = graph.likesPost;
        const auto &likesCmt = graph.likesCmt;

        std::vector<uint32_t> postLikeCount(graph.postNum, 0u);
        std::vector<uint32_t> cmtLikeCount(graph.commentNum, 0u);

        for (VID p = 0; p < graph.personNum; ++p)
        {
            for (auto i = likesPost.offset[p]; i < likesPost.offset[p + 1]; ++i)
                ++postLikeCount[likesPost.value[i]];
            for (auto i = likesCmt.offset[p]; i < likesCmt.offset[p + 1]; ++i)
                ++cmtLikeCount[likesCmt.value[i]];
        }

        // sum likes over messages authored by each person
        auto foldSide = [&](const EdgePack &personMsg, const std::vector<uint32_t> &likeCount)
        {
            for (VID p = 0; p < graph.personNum; ++p)
            {
                uint32_t s = 0;
                for (auto i = personMsg.offset[p]; i < personMsg.offset[p + 1]; ++i)
                    s += likeCount[personMsg.value[i]];
                popularityScoreVec[p] += s;
            }
        };

        foldSide(graph.personPost, postLikeCount);
        foldSide(graph.personCmt, cmtLikeCount);
    }

    /* BI6: Most authoritative users on a given topic
     * description:
     * Given a $tag, find all Persons (person1) that ever created a Message with the $tag.
     * For each of these Persons (person1) compute their "authority score" as follows:
     * • The "authority score" is the sum of "popularity scores" of the Persons (person2)
     *      that liked any of that Person’s Messages with the given $tag (same criterion as for message1).
     * • A Person's (person2) "popularity score" is defined as the total number of likes
     *      (by any Person person3) on any of their Messages (message2).
     */

}

namespace BI6
{
    using namespace BI;
    using namespace GLAP;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace GLAP::Hybrid;

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> personPost;
        DeviceEdgeCSR<VID> personCmt;

        DeviceEdgeCSR<VID> postTag;
        DeviceEdgeCSR<VID> cmtTag;

        // msg -> liker
        DeviceEdgeCSR<VID> postLikers;
        DeviceEdgeCSR<VID> cmtLikers;

        DeviceVector<ID> personIds;

        size_t stagedBytes = 0;
        GPU::StagingHandle staging;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &personPostHost = graph.personPost;
            const auto &personCmtHost = graph.personCmt;
            const auto &postTagHost = graph.postTag;
            const auto &cmtTagHost = graph.cmtTag;
            const auto &postLikersHost = graph.postLikers;
            const auto &cmtLikersHost = graph.cmtLikers;
            const auto &personHost = graph.person;

            stagedBytes =
                personPostHost.offset.size() * sizeof(uint32_t) + personPostHost.value.size() * sizeof(VID) +
                personCmtHost.offset.size() * sizeof(uint32_t) + personCmtHost.value.size() * sizeof(VID) +
                postTagHost.offset.size() * sizeof(uint32_t) + postTagHost.value.size() * sizeof(VID) +
                cmtTagHost.offset.size() * sizeof(uint32_t) + cmtTagHost.value.size() * sizeof(VID) +
                postLikersHost.offset.size() * sizeof(uint32_t) + postLikersHost.value.size() * sizeof(VID) +
                cmtLikersHost.offset.size() * sizeof(uint32_t) + cmtLikersHost.value.size() * sizeof(VID) +
                personHost.id.size() * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            personCmt.copyFromHost(personCmtHost.offset, personCmtHost.value, stageStream);

            postTag.copyFromHost(postTagHost.offset, postTagHost.value, stageStream);
            cmtTag.copyFromHost(cmtTagHost.offset, cmtTagHost.value, stageStream);

            postLikers.copyFromHost(postLikersHost.offset, postLikersHost.value, stageStream);
            cmtLikers.copyFromHost(cmtLikersHost.offset, cmtLikersHost.value, stageStream);

            personIds.copyFromHost(personHost.id, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            personPost.free(stream);
            personCmt.free(stream);
            postTag.free(stream);
            cmtTag.free(stream);
            postLikers.free(stream);
            cmtLikers.free(stream);

            personIds.free(stream);

            staging.release(stream);
        }
    };

    // Stage A (Authority + HasTag)
    struct LikeEdge
    {
        VID msg;
        VID liker;
    };

    struct AuthorLiker
    {
        VID author;
        VID liker;

        bool operator<(const AuthorLiker &o) const
        {
            if (author != o.author)
                return author < o.author;
            return liker < o.liker;
        }
        bool operator==(const AuthorLiker &o) const
        {
            return author == o.author && liker == o.liker;
        }
    };

    struct AuthorityGPUReusableBuffers
    {
        DeviceVector<uint8_t> postHasTag;
        DeviceVector<uint8_t> cmtHasTag;
        DeviceVector<VID> postAuthor;
        DeviceVector<VID> cmtAuthor;
        DeviceVector<LikeEdge> postLikeEdges;
        DeviceVector<LikeEdge> cmtLikeEdges;
        DeviceVector<LikeEdge> postLikeTagged;
        DeviceVector<LikeEdge> cmtLikeTagged;
        DeviceVector<AuthorLiker> pairsPost;
        DeviceVector<AuthorLiker> pairsCmt;
        std::vector<AuthorLiker> hostPairsPost;
        std::vector<AuthorLiker> hostPairsCmt;
        std::vector<AuthorLiker> mergedPairs;

        void ensureCapacity(uint32_t postNum, uint32_t cmtNum, uint32_t postLikeEdgesN, uint32_t cmtLikeEdgesN, cudaStream_t stream)
        {
            postHasTag.resize(postNum, stream);
            cmtHasTag.resize(cmtNum, stream);
            postAuthor.resize(postNum, stream);
            cmtAuthor.resize(cmtNum, stream);
            postLikeEdges.resize(postLikeEdgesN, stream);
            cmtLikeEdges.resize(cmtLikeEdgesN, stream);
            postLikeTagged.resize(postLikeEdgesN, stream);
            cmtLikeTagged.resize(cmtLikeEdgesN, stream);
            pairsPost.resize(postLikeEdgesN, stream);
            pairsCmt.resize(cmtLikeEdgesN, stream);
            hostPairsPost.reserve(postLikeEdgesN);
            hostPairsCmt.reserve(cmtLikeEdgesN);
            mergedPairs.reserve(static_cast<size_t>(postLikeEdgesN) + static_cast<size_t>(cmtLikeEdgesN));
        }

        void release(cudaStream_t stream = 0)
        {
            postHasTag.free(stream);
            cmtHasTag.free(stream);
            postAuthor.free(stream);
            cmtAuthor.free(stream);
            postLikeEdges.free(stream);
            cmtLikeEdges.free(stream);
            postLikeTagged.free(stream);
            cmtLikeTagged.free(stream);
            pairsPost.free(stream);
            pairsCmt.free(stream);
        }
    };

    static inline void
    computeAuthorityCPU_op(const Graph &graph, VID tagVid, uint32_t personNum,
                           std::vector<uint32_t> &authority, std::vector<uint8_t> &hasTag)
    {
        const auto &personPost = graph.personPost;
        const auto &personCmt = graph.personCmt;
        const auto &postTag = graph.postTag;
        const auto &cmtTag = graph.cmtTag;
        const auto &postLikers = graph.postLikers;
        const auto &cmtLikers = graph.cmtLikers;

        const uint32_t postNum = graph.postNum;
        const uint32_t cmtNum = graph.commentNum;

        // 1) postHasTag / cmtHasTag
        auto postHasTag = CPU::Projection<uint8_t>(
            postNum,
            [&](uint32_t postVid) -> uint8_t
            {
                auto b = postTag.offset[postVid];
                auto e = postTag.offset[postVid + 1];
                for (auto i = b; i < e; ++i)
                    if (postTag.value[i] == tagVid)
                        return 1;
                return 0;
            });

        auto cmtHasTag = CPU::Projection<uint8_t>(
            cmtNum,
            [&](uint32_t cmtVid) -> uint8_t
            {
                auto b = cmtTag.offset[cmtVid];
                auto e = cmtTag.offset[cmtVid + 1];
                for (auto i = b; i < e; ++i)
                    if (cmtTag.value[i] == tagVid)
                        return 1;
                return 0;
            });

        // 2) msg -> author maps
        const VID INVALID = static_cast<VID>(~0u);
        std::vector<VID> postAuthor(postNum, INVALID);
        std::vector<VID> cmtAuthor(cmtNum, INVALID);

        CPU::TraversalRange(
            personPost, 0, personNum,
            [&](uint32_t src, uint32_t dst_begin, uint32_t dst_end)
            {
                for (auto i = dst_begin; i < dst_end; ++i)
                    postAuthor[personPost.value[i]] = static_cast<VID>(src);
                return uint8_t{0};
            });

        CPU::TraversalRange(
            personCmt, 0, personNum,
            [&](uint32_t src, uint32_t dst_begin, uint32_t dst_end)
            {
                for (auto i = dst_begin; i < dst_end; ++i)
                    cmtAuthor[personCmt.value[i]] = static_cast<VID>(src);
                return uint8_t{0};
            });

        // 3) Flatten postLikers / cmtLikers to LikeEdge rows
        const uint32_t postLikeEdgesN = static_cast<uint32_t>(postLikers.value.size());
        const uint32_t cmtLikeEdgesN = static_cast<uint32_t>(cmtLikers.value.size());

        auto postLikeEdges = CPU::Projection<LikeEdge>(
            postLikeEdgesN,
            [&](uint32_t eidx) -> LikeEdge
            {
                uint32_t l = 0, r = postNum;
                while (l + 1 < r)
                {
                    uint32_t m = (l + r) >> 1;
                    if (postLikers.offset[m] <= eidx)
                        l = m;
                    else
                        r = m;
                }
                return LikeEdge{static_cast<VID>(l), postLikers.value[eidx]};
            });

        auto cmtLikeEdges = CPU::Projection<LikeEdge>(
            cmtLikeEdgesN,
            [&](uint32_t eidx) -> LikeEdge
            {
                uint32_t l = 0, r = cmtNum;
                while (l + 1 < r)
                {
                    uint32_t m = (l + r) >> 1;
                    if (cmtLikers.offset[m] <= eidx)
                        l = m;
                    else
                        r = m;
                }
                return LikeEdge{static_cast<VID>(l), cmtLikers.value[eidx]};
            });

        // 4) Filter LikeEdge by msgHasTag
        auto postLikeTagged = CPU::Filter<LikeEdge>(
            postLikeEdges,
            [&](const LikeEdge &e)
            {
                return postHasTag[e.msg] != 0;
            });

        auto cmtLikeTagged = CPU::Filter<LikeEdge>(
            cmtLikeEdges,
            [&](const LikeEdge &e)
            {
                return cmtHasTag[e.msg] != 0;
            });

        // 5) Project LikeEdge -> AuthorLiker
        auto pairsPost = CPU::Projection<AuthorLiker>(
            static_cast<uint32_t>(postLikeTagged.size()),
            [&](uint32_t i)
            {
                const auto &e = postLikeTagged[i];
                return AuthorLiker{postAuthor[e.msg], e.liker};
            });

        auto pairsCmt = CPU::Projection<AuthorLiker>(
            static_cast<uint32_t>(cmtLikeTagged.size()),
            [&](uint32_t i)
            {
                const auto &e = cmtLikeTagged[i];
                return AuthorLiker{cmtAuthor[e.msg], e.liker};
            });

        // 6) Distinct and reduce
        std::vector<AuthorLiker> pairs;
        pairs.reserve(pairsPost.size() + pairsCmt.size());
        pairs.insert(pairs.end(), pairsPost.begin(), pairsPost.end());
        pairs.insert(pairs.end(), pairsCmt.begin(), pairsCmt.end());

        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());

        authority.assign(personNum, 0u);
        hasTag.assign(personNum, 0u);

        for (const auto &al : pairs)
        {
            if (al.author == INVALID)
                continue;

            hasTag[al.author] = 1;
            authority[al.author] += popularityScoreVec[al.liker];
        }
    }

    static inline void
    computeAuthorityGPU_op(const GPUPipelineContext &ctx, VID tagVid,
                           uint32_t personNum, uint32_t postNum, uint32_t cmtNum,
                           std::vector<uint32_t> &authority, std::vector<uint8_t> &hasTag,
                           AuthorityGPUReusableBuffers &buf,
                           StreamExecutor &streams)
    {
        auto defaultHandle = streams.at(0);
        // Two independent streams for Post / Comment branches
        auto postHandle = streams.next();
        auto cmtHandle = streams.next();
        auto postStream = postHandle.stream;
        auto cmtStream = cmtHandle.stream;

        const uint32_t postLikeEdgesN = static_cast<uint32_t>(ctx.postLikers.dst.size());
        const uint32_t cmtLikeEdgesN = static_cast<uint32_t>(ctx.cmtLikers.dst.size());
        buf.ensureCapacity(postNum, cmtNum, postLikeEdgesN, cmtLikeEdgesN, streams.get_default_stream());
        auto bufferReady = streams.record_event(defaultHandle);

        streams.wait_on(postHandle, ctx.staging.readyEvent);
        streams.wait_on(cmtHandle, ctx.staging.readyEvent);
        streams.wait_on(postHandle, bufferReady);
        streams.wait_on(cmtHandle, bufferReady);

        // 1) postHasTag / cmtHasTag
        GPU::Projection<uint8_t>(
            postNum,
            GPU::makeSelector(
                [toff = ctx.postTag.offsets.data,
                 tdst = ctx.postTag.dst.data,
                 tagVid] __device__(uint32_t postVid) -> uint8_t
                {
                    uint32_t b = toff[postVid];
                    uint32_t e = toff[postVid + 1];
                    for (uint32_t i = b; i < e; ++i)
                        if (tdst[i] == tagVid)
                            return 1;
                    return 0;
                }),
            buf.postHasTag, postStream);

        GPU::Projection<uint8_t>(
            cmtNum,
            GPU::makeSelector(
                [toff = ctx.cmtTag.offsets.data,
                 tdst = ctx.cmtTag.dst.data,
                 tagVid] __device__(uint32_t cmtVid) -> uint8_t
                {
                    uint32_t b = toff[cmtVid];
                    uint32_t e = toff[cmtVid + 1];
                    for (uint32_t i = b; i < e; ++i)
                        if (tdst[i] == tagVid)
                            return 1;
                    return 0;
                }),
            buf.cmtHasTag, cmtStream);

        // 2) msg -> author maps
        // Fill with invalid marker
        cudaMemsetAsync(buf.postAuthor.data, 0xFF, postNum * sizeof(VID), postStream);
        cudaMemsetAsync(buf.cmtAuthor.data, 0xFF, cmtNum * sizeof(VID), cmtStream);

        GPU::NullFilter trueSrc;
        GPU::NullFilter trueDst;

        const uint32_t sb = 0;

        auto postAuthorProcess =
            [out = buf.postAuthor.data, sb] __device__(uint32_t local_src, VID postVid)
        {
            out[postVid] = static_cast<VID>(sb + local_src);
        };

        auto cmtAuthorProcess =
            [out = buf.cmtAuthor.data, sb] __device__(uint32_t local_src, VID cmtVid)
        {
            out[cmtVid] = static_cast<VID>(sb + local_src);
        };

        GPU::TraversalEdges<VID>(
            ctx.personPost, 0, personNum,
            0, ctx.personPost.dst.size(),
            trueSrc, trueDst, postAuthorProcess, postStream);

        GPU::TraversalEdges<VID>(
            ctx.personCmt, 0, personNum,
            0, ctx.personCmt.dst.size(),
            trueSrc, trueDst, cmtAuthorProcess, cmtStream);

        // 3) Flatten postLikers / cmtLikers to LikeEdge rows
        GPU::Projection<LikeEdge>(
            postLikeEdgesN,
            GPU::makeSelector(
                [off = ctx.postLikers.offsets.data,
                 dst = ctx.postLikers.dst.data,
                 postNum] __device__(uint32_t eidx) -> LikeEdge
                {
                    // Find postVid where off[postVid] <= eidx < off[postVid+1]
                    uint32_t l = 0, r = postNum;
                    while (l + 1 < r)
                    {
                        uint32_t m = (l + r) >> 1;
                        if (off[m] <= eidx)
                            l = m;
                        else
                            r = m;
                    }
                    VID postVid = static_cast<VID>(l);
                    VID liker = dst[eidx];
                    return LikeEdge{postVid, liker};
                }),
            buf.postLikeEdges, postStream);

        GPU::Projection<LikeEdge>(
            cmtLikeEdgesN,
            GPU::makeSelector(
                [off = ctx.cmtLikers.offsets.data,
                 dst = ctx.cmtLikers.dst.data,
                 cmtNum] __device__(uint32_t eidx) -> LikeEdge
                {
                    uint32_t l = 0, r = cmtNum;
                    while (l + 1 < r)
                    {
                        uint32_t m = (l + r) >> 1;
                        if (off[m] <= eidx)
                            l = m;
                        else
                            r = m;
                    }
                    VID cmtVid = static_cast<VID>(l);
                    VID liker = dst[eidx];
                    return LikeEdge{cmtVid, liker};
                }),
            buf.cmtLikeEdges, cmtStream);

        // 4) Filter LikeEdge by msgHasTag
        GPU::Filter<LikeEdge>(
            buf.postLikeEdges,
            GPU::makePredicate(
                [mask = buf.postHasTag.data] __device__(const LikeEdge &e)
                {
                    return mask[e.msg] != 0;
                }),
            buf.postLikeTagged, postStream, postHandle.event);

        GPU::Filter<LikeEdge>(
            buf.cmtLikeEdges,
            GPU::makePredicate(
                [mask = buf.cmtHasTag.data] __device__(const LikeEdge &e)
                {
                    return mask[e.msg] != 0;
                }),
            buf.cmtLikeTagged, cmtStream, cmtHandle.event);

        // Ensure size is safe to read
        cudaEventSynchronize(postHandle.event);
        cudaEventSynchronize(cmtHandle.event);

        // 5) Project LikeEdge -> AuthorLiker
        GPU::Projection<AuthorLiker>(
            buf.postLikeTagged.size(),
            GPU::makeSelector(
                [edges = buf.postLikeTagged.data,
                 author = buf.postAuthor.data] __device__(uint32_t i) -> AuthorLiker
                {
                    LikeEdge e = edges[i];
                    return AuthorLiker{author[e.msg], e.liker};
                }),
            buf.pairsPost, postStream);

        GPU::Projection<AuthorLiker>(
            buf.cmtLikeTagged.size(),
            GPU::makeSelector(
                [edges = buf.cmtLikeTagged.data,
                 author = buf.cmtAuthor.data] __device__(uint32_t i) -> AuthorLiker
                {
                    LikeEdge e = edges[i];
                    return AuthorLiker{author[e.msg], e.liker};
                }),
            buf.pairsCmt, cmtStream);

        // 6) Copy pairs to host and do exact distinct+reduce
        buf.hostPairsPost.clear();
        buf.hostPairsCmt.clear();
        buf.pairsPost.copyToHost(buf.hostPairsPost, postStream);
        buf.pairsCmt.copyToHost(buf.hostPairsCmt, cmtStream);

        auto postReady = streams.record_event(postHandle);
        auto cmtReady = streams.record_event(cmtHandle);

        cudaEventSynchronize(postReady);
        cudaEventSynchronize(cmtReady);

        auto &pairs = buf.mergedPairs;
        pairs.clear();
        pairs.insert(pairs.end(), buf.hostPairsPost.begin(), buf.hostPairsPost.end());
        pairs.insert(pairs.end(), buf.hostPairsCmt.begin(), buf.hostPairsCmt.end());

        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());

        authority.assign(personNum, 0u);
        hasTag.assign(personNum, 0u);

        const VID INVALID = static_cast<VID>(~0u);

        for (const auto &al : pairs)
        {
            if (al.author == INVALID)
                continue;

            hasTag[al.author] = 1;
            authority[al.author] += popularityScoreVec[al.liker];
        }
    }

    // Stage B (Final pipeline)
    struct Row
    {
        VID p;
        uint32_t score;
        uint8_t found;
    };

    static inline std::vector<Result>
    finalPipelineCPU_op(const Graph &graph,
                        const std::vector<uint32_t> &authority,
                        const std::vector<uint8_t> &hasTag,
                        uint32_t personNum)
    {
        const auto &person = graph.person;

        auto rows = CPU::Projection<Row>(
            personNum,
            [&](uint32_t i)
            {
                return Row{static_cast<VID>(i), authority[i], hasTag[i]};
            });

        auto filtered = CPU::Filter<Row>(
            rows,
            [](const Row &r)
            {
                return r.found != 0;
            });

        auto materialized = CPU::Projection<Result>(
            static_cast<uint32_t>(filtered.size()),
            [&](uint32_t i)
            {
                const auto &r = filtered[i];
                return Result{person.id[r.p], r.score};
            });

        return CPU::TopK(materialized, LIMIT);
    }

    struct GRow
    {
        ID pid;
        uint32_t score;
        uint8_t found;

        __host__ __device__ bool operator<(const GRow &o) const
        {
            if (score != o.score)
                return score > o.score;
            return pid < o.pid;
        }
    };

    struct FinalGPUReusableBuffers
    {
        DeviceVector<uint32_t> auth;
        DeviceVector<uint8_t> found;
        DeviceVector<GRow> rows;
        DeviceVector<GRow> filtered;
        DeviceVector<Result> results;
        std::vector<Result> hostResults;

        void ensureCapacity(uint32_t personNum, cudaStream_t stream)
        {
            auth.resize(personNum, stream);
            found.resize(personNum, stream);
            rows.resize(personNum, stream);
            filtered.resize(personNum, stream);
            results.resize(personNum, stream);
            hostResults.reserve(personNum);
        }

        void release(cudaStream_t stream = 0)
        {
            auth.free(stream);
            found.free(stream);
            rows.free(stream);
            filtered.free(stream);
            results.free(stream);
        }
    };

    static inline std::vector<Result>
    finalPipelineGPU_op(const GPUPipelineContext &ctx,
                        const std::vector<uint32_t> &authority,
                        const std::vector<uint8_t> &hasTag,
                        uint32_t personNum,
                        FinalGPUReusableBuffers &buf,
                        cudaStream_t stream)
    {
        buf.ensureCapacity(personNum, stream);
        buf.auth.copyFromHost(authority, stream);
        buf.found.copyFromHost(hasTag, stream);

        GPU::Projection<GRow>(
            personNum,
            GPU::makeSelector(
                [ids = ctx.personIds.data,
                 a = buf.auth.data,
                 f = buf.found.data] __device__(uint32_t i) -> GRow
                {
                    return GRow{ids[i], a[i], f[i]};
                }),
            buf.rows, stream);

        // Filter(found)
        GPU::Filter<GRow>(
            buf.rows,
            GPU::makePredicate(
                [] __device__(const GRow &r)
                {
                    return r.found != 0;
                }),
            buf.filtered, stream);

        cudaStreamSynchronize(stream);

        // Projection<Result>
        GPU::Projection<Result>(
            buf.filtered.size(),
            GPU::makeSelector(
                [rows = buf.filtered.data] __device__(uint32_t i) -> Result
                {
                    GRow r = rows[i];
                    return Result{r.pid, r.score};
                }),
            buf.results, stream);

        cudaStreamSynchronize(stream);

        // TopK
        uint32_t k = std::min<uint32_t>(LIMIT, buf.results.size());
        auto &out = buf.hostResults;
        out.clear();

        if (k > 0)
        {
            DeviceVector<Result> dTop = GPU::TopK<Result>(buf.results, k, stream);
            out.resize(k);
            dTop.copyToHost(out.data(), k, stream);
            cudaStreamSynchronize(stream);
            dTop.free(stream);
        }

        return out;
    }

    struct Runtime
    {
        std::unique_ptr<StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        std::vector<uint32_t> authority;
        std::vector<uint8_t> hasTag;
        AuthorityGPUReusableBuffers authorityGpuBuf;
        FinalGPUReusableBuffers finalGpuBuf;
    };

    inline void initRuntime(const Config &cfg, Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        const uint32_t personNum = graph.personNum;
        const size_t coarse_in =
            (graph.personPost.value.size() + graph.personCmt.value.size() +
             graph.postLikers.value.size() + graph.cmtLikers.value.size()) *
            sizeof(VID);

        if (cfg.pool_optimization)
        {
            size_t coarse_peak =
                coarse_in + static_cast<size_t>(graph.postLikers.value.size()) * sizeof(AuthorLiker) +
                static_cast<size_t>(graph.cmtLikers.value.size()) * sizeof(AuthorLiker) +
                static_cast<size_t>(personNum) * (sizeof(uint32_t) + sizeof(uint8_t)) * 2;
            GPU::AsyncMemPool::Instance().autoTunePoolThreshold(coarse_peak, coarse_in);
            GPU::HostMemPool::Instance().useCustomPool(0);
        }

        runtime.streams = std::make_unique<StreamExecutor>(cfg.num_streams);
        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        auto defaultStream = runtime.streams->get_default_stream();
        runtime.gpuStage.launch(graph, stageStream);
        runtime.authority.assign(personNum, 0u);
        runtime.hasTag.assign(personNum, 0u);
        runtime.authorityGpuBuf.ensureCapacity(
            graph.postNum,
            graph.commentNum,
            static_cast<uint32_t>(graph.postLikers.value.size()),
            static_cast<uint32_t>(graph.cmtLikers.value.size()),
            defaultStream);
        runtime.finalGpuBuf.ensureCapacity(personNum, defaultStream);
    }

    inline void releaseRuntime(Runtime &runtime)
    {
        if (runtime.streams == nullptr)
        {
            return;
        }

        auto stageStream = runtime.streams->get_stream(std::min(1, runtime.streams->num_streams() - 1));
        auto defaultStream = runtime.streams->get_default_stream();
        runtime.authorityGpuBuf.release(defaultStream);
        runtime.finalGpuBuf.release(defaultStream);
        runtime.gpuStage.release(stageStream);
        runtime.streams.reset();
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &tagMap = graph.tagMap;

        const uint32_t personNum = graph.personNum;
        const uint32_t postNum = graph.postNum;
        const uint32_t cmtNum = graph.commentNum;
        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = streams.get_default_stream();

        double t0 = timestamp();
        double mem_time = 0.0;
        auto &authority = runtime.authority;
        auto &hasTag = runtime.hasTag;
        auto &gpuStage = runtime.gpuStage;
        auto &authorityGpuBuf = runtime.authorityGpuBuf;
        auto &finalGpuBuf = runtime.finalGpuBuf;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const VID tagVid = tagMap.at(param.tag);

            std::vector<OperationType> plan = {
                OperationType::Projection,
                OperationType::Traversal,
                OperationType::Projection,
                OperationType::Filter,
                OperationType::Projection,
                OperationType::Projection,
                OperationType::Filter,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());

            const size_t traversal_src = static_cast<size_t>(personNum);
            const size_t traversal_edges = max(graph.personPost.value.size(), graph.personCmt.value.size());
            infos[1].src = traversal_src;
            infos[1].edges = traversal_edges;
            infos[1].atomic_process = false;

            attachStagingProbe(infos[0], gpuStage.staging, personNum * sizeof(uint32_t) + personNum * sizeof(uint8_t),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec firstPipe{{0, 1, 2, 3, 4}, gpuStage.stagedBytes, DataComplexity::Simple};

            attachStagingProbe(infos[5], gpuStage.staging, LIMIT * sizeof(Result),
                               static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec finalPipe{{5, 6, 7}, gpuStage.stagedBytes, DataComplexity::Simple};

            // manual tuning: prefer GPU to wait for data staging
            infos[0].preferredBackend = Backend::GPU;
            infos[0].hasUserPreference = true;

            DynamicScheduler dyn(scheduler, plan, infos, {firstPipe, finalPipe});

            // Stage A: Authority block
            auto s_auth = dyn.decideNext();
            Backend authBackend = s_auth.backend;

            std::fill(authority.begin(), authority.end(), 0u);
            std::fill(hasTag.begin(), hasTag.end(), 0u);

            if (authBackend == Backend::CPU)
            {
                computeAuthorityCPU_op(graph, tagVid, personNum, authority, hasTag);

                dyn.commit(s_auth, (size_t)personNum * (sizeof(uint32_t) + sizeof(uint8_t)));
            }
            else
            {

                if (s_auth.waitBeforeExecute && s_auth.waitFn)
                    s_auth.waitFn();

                computeAuthorityGPU_op(gpuStage, tagVid,
                                       personNum, postNum, cmtNum,
                                       authority, hasTag,
                                       authorityGpuBuf,
                                       streams);

                dyn.commit(s_auth, (size_t)personNum * (sizeof(uint32_t) + sizeof(uint8_t)));
            }

            // Stage B: Final pipeline
            auto s_pipe = dyn.decideNext();
            Backend pipeBackend = s_pipe.backend;

            std::vector<Result> results;

            if (pipeBackend == Backend::CPU)
            {
                results = finalPipelineCPU_op(graph, authority, hasTag, personNum);
                dyn.commit(s_pipe, (size_t)results.size() * sizeof(Result));
            }
            else
            {
                if (s_pipe.waitBeforeExecute && s_pipe.waitFn)
                    s_pipe.waitFn();

                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);
                results = finalPipelineGPU_op(gpuStage, authority, hasTag,
                                              personNum, finalGpuBuf, defaultStream);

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
} // namespace BI6
