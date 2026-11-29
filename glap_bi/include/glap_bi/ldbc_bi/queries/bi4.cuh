#pragma once
#include "config.h"
#include "graph/types.h"
#include "graph/utils.h"
#include <cuda_runtime.h>
#include "graph/ops.cuh"

/* Read parameters */
namespace BI4
{
    using namespace BI;

    // Param - date:DATE
    struct Param
    {
        Date date;
    };

    bool readParams(std::string sf, std::vector<Param> &params, std::string a_b = "")
    {
        std::string filepath_param = "dataset/ldbc/parameters/parameters-sf" + sf + "/";
        std::string csv_name = "bi-4" + a_b + ".csv";
        std::string filename = filepath_param + csv_name;
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            Date date = stoDate(fields[0]);
            params.push_back(Param{date});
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
        printf("%d-Parameter: %s\n", pi, formatDate(param.date).c_str());
    }
}

/* Main function */
namespace BI4
{
    static const int LIMIT = 100;

    struct Result
    {
        ID personId;
        String firstName;
        String lastName;
        DateTime creationDate;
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
            printf("\t%lu,%s,%s,%s,%u\n", result.personId,
                   BI::csvEscape(result.firstName).c_str(), BI::csvEscape(result.lastName).c_str(),
                   formatDateTime(result.creationDate).c_str(), result.messageCount);
        }
        printf("\n");
    }

    struct TopForum
    {
        BI::VID forumVid;
        ID forumId;
        uint32_t memberCount;
        bool operator<(const TopForum &other) const
        {
            if (memberCount != other.memberCount)
                return memberCount > other.memberCount;
            else
                return forumId < other.forumId;
        }
    };

    std::vector<TopForum> popularForums;

    /* precomputaion for bi4 */
    void precompute(BI::Graph &graph)
    {
        uint32_t countryNum = graph.countryNum;
        auto &cntyCity = graph.cntyCity;
        auto &cityPerson = graph.cityPerson;

        auto &forum = graph.forum;
        auto &forumMember = graph.forumPerson;
        uint32_t forumNum = graph.forumNum;
        BI::RangeIndex cntyPerson;

        // get range of person.vid
        for (auto i = 0; i < countryNum; ++i)
        {
            auto end_city = cntyCity.offset[i + 1];
            auto end_person = cityPerson.offset[end_city];
            cntyPerson.addValue(end_person);
        }

        // find popular forums
        popularForums.clear();
        for (uint32_t i = 0; i < forumNum; i++)
        {
            std::vector<uint32_t> members(countryNum, 0);
            auto start = forumMember.offset[i];
            auto end = forumMember.offset[i + 1];
            for (auto j = start; j < end; j++)
            {
                auto perVid = forumMember.value[j];
                // find the range containing the person
                // note that a person can just be in one place
                auto it = std::upper_bound(cntyPerson.offset.begin(), cntyPerson.offset.end(), perVid);
                // calculate the index of the start of the range
                // note that it will never point to the 1st because vid>=0, then it >= 2(idx >)
                auto idx = std::distance(cntyPerson.offset.begin(), --it);
                members[idx] += 1;
            }
            // find max in members
            auto max_iterator = std::max_element(members.begin(), members.end());
            uint32_t memberCount = *max_iterator;
            popularForums.push_back(TopForum{i, forum.id[i], memberCount});
        }
    }

    /* BI4: Top message creators by country
     * description:
     * Find the most popular Forums by Country, where the popularity of a Forum is measured by
     * the number of members that Forum has from a given Country
     * and the Forum was created after a given $date.
     *
     * Calculate the top 100 most popular Forums. If a Forum is popular in multiple countries,
     * it should only be calculated once with its largest membership.
     * In case of a tie, the Forum with the smaller id value should be selected.
     *
     * For each member Person of the 100 most popular Forums,
     * count the number of Messages (messageCount) they made in any of those (most popular) Forums.
     * Also include those member Persons who have not posted any Messages (have a messageCount of 0).
     */

}

namespace BI4
{
    using namespace GLAP;
    using namespace GLAP::Hybrid;
    using namespace GLAP::CPU;
    using namespace GLAP::GPU;
    using namespace BI;

    struct PersonCount
    {
        ID personId;
        VID personVid;
        uint32_t messageCount;

        __host__ __device__ bool operator<(const PersonCount &other) const
        {
            if (messageCount != other.messageCount)
                return messageCount > other.messageCount;
            return personId < other.personId;
        }
    };

    struct GPUPipelineContext
    {
        DeviceEdgeCSR<VID> forumMembers;
        DeviceEdgeCSR<VID> personPost;
        DeviceEdgeCSR<VID> personCmt;
        DeviceArray<VID> postForum;
        DeviceArray<VID> cmtForum;
        DeviceArray<ID> personIds;
        GPU::StagingHandle staging;
        size_t stagedBytes = 0;

        void launch(const Graph &graph, cudaStream_t stageStream)
        {
            const auto &forumMember = graph.forumPerson;
            const auto &personPostHost = graph.personPost;
            const auto &personCmtHost = graph.personCmt;

            stagedBytes = (forumMember.offset.size() + personPostHost.offset.size() + personCmtHost.offset.size()) * sizeof(uint32_t) +
                          (forumMember.value.size() + personPostHost.value.size() + personCmtHost.value.size()) * sizeof(uint32_t) +
                          (graph.postForum.size() + graph.cmtForum.size()) * sizeof(VID) +
                          graph.person.id.size() * sizeof(ID);

            staging.begin(stageStream, stagedBytes);

            forumMembers.copyFromHost(forumMember.offset, forumMember.value, stageStream);
            personPost.copyFromHost(personPostHost.offset, personPostHost.value, stageStream);
            personCmt.copyFromHost(personCmtHost.offset, personCmtHost.value, stageStream);
            postForum.copyFromHost(graph.postForum, stageStream);
            cmtForum.copyFromHost(graph.cmtForum, stageStream);
            personIds.copyFromHost(graph.person.id, stageStream);

            staging.markReady();
        }

        void release(cudaStream_t stream = 0)
        {
            forumMembers.free(stream);
            personPost.free(stream);
            personCmt.free(stream);
            postForum.free(stream);
            cmtForum.free(stream);
            personIds.free(stream);
            staging.release(stream);
            stagedBytes = 0;
        }
    };

    struct GPUReusableBuffers
    {
        DeviceVector<VID> members;
        DeviceVector<VID> distinctMembers;
        DeviceVector<uint32_t> postCounts;
        DeviceVector<uint32_t> cmtCounts;
        DeviceVector<PersonCount> personCounts;
        DeviceArray<uint8_t> forumMask;
        DeviceArray<uint32_t> counter;
        GPU::PinnedHostBuffer<uint32_t> hostCounter;

        void ensureCapacity(uint32_t memberCap, uint32_t personCap, uint32_t forumCap, cudaStream_t stream)
        {
            members.resize(memberCap, stream);
            distinctMembers.resize(personCap, stream);
            postCounts.resize(personCap, stream);
            cmtCounts.resize(personCap, stream);
            personCounts.resize(personCap, stream);

            if (forumMask.data == nullptr)
                forumMask.allocate(forumCap, stream);
            if (counter.data == nullptr)
                counter.allocate(1, stream);
            if (hostCounter.data == nullptr)
                hostCounter.allocate(1);
        }

        void reset(uint32_t forumCap, cudaStream_t stream)
        {
            cudaMemsetAsync(counter.data, 0, sizeof(uint32_t), stream);
            cudaMemsetAsync(forumMask.data, 0, static_cast<size_t>(forumCap) * sizeof(uint8_t), stream);
        }

        void release(cudaStream_t stream = 0)
        {
            members.free(stream);
            distinctMembers.free(stream);
            postCounts.free(stream);
            cmtCounts.free(stream);
            personCounts.free(stream);
            forumMask.free(stream);
            counter.free(stream);
            hostCounter.free();
        }
    };

    struct HostReusableBuffers
    {
        GPU::PinnedHostBuffer<uint8_t> forumMask;
        std::vector<uint8_t> personMask;
        std::vector<VID> members;
        std::vector<VID> distinctMembers;
        std::vector<PersonCount> personCounts;
        std::vector<uint32_t> postCounts;
        std::vector<uint32_t> cmtCounts;

        void ensureCapacity(size_t forumCap, size_t memberCap, size_t personCap)
        {
            forumMask.allocate(forumCap);
            std::fill(forumMask.begin(), forumMask.end(), 0);
            personMask.assign(personCap, 0);
            members.reserve(memberCap);
            distinctMembers.reserve(personCap);
            personCounts.reserve(personCap);
            postCounts.reserve(personCap);
            cmtCounts.reserve(personCap);
        }

        void resetMasks()
        {
            std::fill(forumMask.begin(), forumMask.end(), 0);
            std::fill(personMask.begin(), personMask.end(), 0);
        }

        void release()
        {
            forumMask.free();
        }
    };

    struct Runtime
    {
        std::unique_ptr<GPU::StreamExecutor> streams;
        GPUPipelineContext gpuStage;
        GPUReusableBuffers gpuBuf;
        HostReusableBuffers hostBuf;
    };

    inline void initRuntime(const Config &cfg, BI::Graph &graph, Runtime &runtime)
    {
        if (runtime.streams != nullptr)
        {
            return;
        }

        auto &forumMember = graph.forumPerson;
        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        auto &postForum = graph.postForum;
        auto &cmtForum = graph.cmtForum;
        auto &asyncMemPool = GPU::AsyncMemPool::Instance();
        auto &hostMemPool = GPU::HostMemPool::Instance();
        const auto forumNum = graph.forumNum;
        const auto personNum = graph.personNum;

        size_t graphInputBytes =
            (forumMember.offset.size() + personPost.offset.size() + personCmt.offset.size()) * sizeof(uint32_t) +
            (forumMember.value.size() + personPost.value.size() + personCmt.value.size()) * sizeof(uint32_t) +
            (postForum.size() + cmtForum.size()) * sizeof(VID) +
            graph.person.id.size() * sizeof(ID);

        if (cfg.pool_optimization)
        {
            size_t traversalUpper = (forumMember.value.size() + personPost.value.size() + personCmt.value.size()) * sizeof(VID);
            asyncMemPool.autoTunePoolThreshold(graphInputBytes + traversalUpper, graphInputBytes);
            hostMemPool.useCustomPool(0);
        }

        runtime.streams = std::make_unique<GPU::StreamExecutor>(cfg.num_streams);
        auto defaultHandle = runtime.streams->at(0);
        auto defaultStream = defaultHandle.stream;
        auto stageStream = runtime.streams->num_streams() > 1 ? runtime.streams->at(1).stream : defaultHandle.stream;

        runtime.gpuStage.launch(graph, stageStream);
        runtime.gpuBuf.ensureCapacity(static_cast<uint32_t>(forumMember.value.size()), static_cast<uint32_t>(personNum), static_cast<uint32_t>(forumNum), defaultStream);
        runtime.hostBuf.ensureCapacity(forumNum, forumMember.value.size(), personNum);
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

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params, Runtime &runtime)
    {
        auto &forumMember = graph.forumPerson;
        auto &personPost = graph.personPost;
        auto &personCmt = graph.personCmt;
        auto &postForum = graph.postForum;
        auto &cmtForum = graph.cmtForum;
        auto &person = graph.person;
        const auto forumNum = graph.forumNum;
        const auto personNum = graph.personNum;

        double comp_time_start = timestamp();
        double mem_time = 0.0;

        size_t graphInputBytes =
            (forumMember.offset.size() + personPost.offset.size() + personCmt.offset.size()) * sizeof(uint32_t) +
            (forumMember.value.size() + personPost.value.size() + personCmt.value.size()) * sizeof(uint32_t) +
            (postForum.size() + cmtForum.size()) * sizeof(VID) +
            person.id.size() * sizeof(ID);

        auto &streams = *runtime.streams;
        auto defaultHandle = streams.at(0);
        auto defaultStream = defaultHandle.stream;
        auto &gpuStage = runtime.gpuStage;
        auto &gpuBuf = runtime.gpuBuf;
        auto &hostBuf = runtime.hostBuf;

        for (uint32_t pi = 0; pi < cfg.num_params; ++pi)
        {
            const auto &param = params[pi];
            const DateTime date = param.date;

            std::vector<PersonCount> topPersons;
            std::vector<Result> results;

            auto candidateForums = CPU::Filter<TopForum>(
                popularForums,
                [&](const TopForum &tf)
                {
                    return graph.forum.creationDate[tf.forumVid] > date;
                });

            auto topForums = CPU::TopK(candidateForums, 100);
            if (topForums.empty())
            {
                printParam(pi, param);
                printResults(results);
                continue;
            }

            hostBuf.resetMasks();
            uint32_t memberUpperBound = 0;
            for (const auto &tf : topForums)
            {
                hostBuf.forumMask[tf.forumVid] = 1;
                auto begin = forumMember.offset[tf.forumVid];
                auto end = forumMember.offset[tf.forumVid + 1];
                memberUpperBound += static_cast<uint32_t>(end - begin);
            }

            memberUpperBound = std::max<uint32_t>(memberUpperBound, 1u);
            gpuBuf.ensureCapacity(memberUpperBound, static_cast<uint32_t>(personNum), static_cast<uint32_t>(forumNum), defaultStream);

            hostBuf.members.clear();
            hostBuf.distinctMembers.clear();
            hostBuf.personCounts.clear();

            std::vector<OperationType> plan = {
                OperationType::Traversal,
                OperationType::GroupBy,
                OperationType::Aggregate,
                OperationType::Traversal,
                OperationType::Projection,
                OperationType::TopK};

            std::vector<ScheduleInfo> infos(plan.size());
            size_t memberBytes = static_cast<size_t>(memberUpperBound) * sizeof(VID);
            size_t personBytes = static_cast<size_t>(personNum) * sizeof(PersonCount);

            infos[0] = ScheduleInfo(memberBytes + graphInputBytes, OperationType::Traversal, DataComplexity::Simple);
            infos[0].src = static_cast<size_t>(topForums.size());
            infos[0].edges = static_cast<size_t>(memberUpperBound);
            infos[0].atomic_process = true;
            attachStagingProbe(infos[0], gpuStage.staging, memberBytes, static_cast<double>(cfg.copy_speed), defaultStream);

            // [1, 2] pipeline
            infos[1] = ScheduleInfo(memberBytes + graphInputBytes, OperationType::GroupBy, DataComplexity::Simple);
            attachStagingProbe(infos[1], gpuStage.staging, personBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipe1{{1, 2}, memberBytes + graphInputBytes, DataComplexity::Simple};

            // [3, 4] pipeline
            infos[3] = ScheduleInfo(personBytes + graphInputBytes, OperationType::Projection, DataComplexity::Simple);
            const size_t post_edges = static_cast<size_t>(personPost.value.size());
            const size_t cmt_edges = static_cast<size_t>(personCmt.value.size());
            const size_t traversal_edges = post_edges > cmt_edges ? post_edges : cmt_edges;
            infos[3].src = static_cast<size_t>(personNum);
            infos[3].edges = traversal_edges;
            infos[3].atomic_process = false;
            attachStagingProbe(infos[3], gpuStage.staging, personBytes, static_cast<double>(cfg.copy_speed), defaultStream);
            PipelineSpec pipe2{{3, 4}, personBytes + graphInputBytes, DataComplexity::Simple};

            infos[5] = ScheduleInfo(LIMIT * sizeof(PersonCount) + graphInputBytes, OperationType::TopK, DataComplexity::Simple);
            attachStagingProbe(infos[5], gpuStage.staging, LIMIT * sizeof(PersonCount), static_cast<double>(cfg.copy_speed), defaultStream);

            DynamicScheduler dynSched(scheduler, plan, infos, {pipe1, pipe2});

            // Step 0: Traversal (collect members of top forums)
            auto s_trav = dynSched.decideNext();
            Backend travBackend = s_trav.backend;

            uint32_t memberCount = 0;
            size_t producedBytes = 0;
            bool membersOnDevice = false;
            bool membersOnHost = false;

            if (memberUpperBound == 0)
            {
                hostBuf.members.clear();
                membersOnHost = true;
            }
            else if (travBackend == Backend::GPU)
            {
                if (s_trav.waitBeforeExecute && s_trav.waitFn)
                    s_trav.waitFn();

                auto stream = defaultHandle.stream;
                streams.wait_on(defaultHandle, gpuStage.staging.readyEvent);
                gpuBuf.reset(static_cast<uint32_t>(forumNum), stream);
                gpuBuf.members.resize(memberUpperBound, stream);
                auto bufferReady = streams.record_event(defaultHandle);

                auto processMember = [out = gpuBuf.members.data,
                                      counter = gpuBuf.counter.data] __device__(uint32_t, uint32_t personVid)
                {
                    uint32_t idx = atomicAdd(counter, 1u);
                    out[idx] = personVid;
                };

                for (const auto &tf : topForums)
                {
                    auto handle = streams.next();
                    streams.wait_on(handle, bufferReady);
                    GPU::TraversalEdges(
                        gpuStage.forumMembers,
                        static_cast<uint32_t>(tf.forumVid), 1,
                        0, gpuStage.forumMembers.dst.size(),
                        GPU::NullFilter{}, GPU::NullFilter{},
                        processMember,
                        handle.stream);
                }
                streams.sync();

                gpuBuf.counter.copyToHost(gpuBuf.hostCounter.data, 1, stream);
                gpuBuf.members.setsize(gpuBuf.counter.data, stream);
                cudaStreamSynchronize(stream);

                memberCount = gpuBuf.hostCounter.data[0];
                producedBytes = static_cast<size_t>(memberCount) * sizeof(VID);
                membersOnDevice = memberCount > 0;
            }
            else
            {
                auto trueFilter = [](uint32_t)
                { return true; };
                auto collectMember = [](uint32_t, uint32_t personVid)
                { return personVid; };

                for (const auto &tf : topForums)
                {
                    auto part = CPU::TraversalEdges(
                        forumMember,
                        tf.forumVid, tf.forumVid + 1,
                        trueFilter, trueFilter,
                        collectMember,
                        forumMember.value.size());

                    hostBuf.members.insert(hostBuf.members.end(), part.begin(), part.end());
                }

                memberCount = static_cast<uint32_t>(hostBuf.members.size());
                producedBytes = hostBuf.members.size() * sizeof(VID);
                membersOnHost = memberCount > 0;
            }

            dynSched.commit(s_trav, producedBytes);

            // Step 1: GroupBy + Aggregate (distinct members)
            auto s_group = dynSched.decideNext();
            Backend groupBackend = s_group.backend;

            bool distinctOnDevice = false;
            bool distinctOnHost = false;
            bool countsOnDevice = false;

            if (memberCount == 0)
            {
                hostBuf.distinctMembers.clear();
                distinctOnHost = true;
            }
            else if (groupBackend == Backend::GPU)
            {
                auto stream = defaultStream;
                if (!membersOnDevice)
                {
                    gpuBuf.members.copyFromHost(hostBuf.members, stream);
                }

                auto groups = GPU::GroupBy<VID, VID>(
                    gpuBuf.members,
                    [] __device__(const VID &p)
                    { return p; },
                    stream);

                gpuBuf.distinctMembers.free(stream);
                gpuBuf.distinctMembers = GPU::Aggregate<VID, VID, VID>(
                    groups,
                    [] __device__(const VID &key, const VID *, uint32_t)
                    { return key; },
                    stream);

                distinctOnDevice = gpuBuf.distinctMembers.size() > 0;
                gpuBuf.distinctMembers.copyToHost(hostBuf.distinctMembers, stream);
                cudaStreamSynchronize(stream);
                distinctOnHost = true;
                groups.free(stream);
            }
            else
            {
                if (!membersOnHost)
                {
                    gpuBuf.members.copyToHost(hostBuf.members, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                }

                auto groups = CPU::GroupBy<VID, VID, VIDHash>(
                    hostBuf.members,
                    [](const VID &p) -> VID
                    { return p; });

                hostBuf.distinctMembers = CPU::Aggregate<decltype(groups), VID>(
                    groups,
                    [](const VID &p, const std::vector<VID> &)
                    { return p; });
                distinctOnHost = true;
            }

            if (!hostBuf.distinctMembers.empty())
            {
                for (auto p : hostBuf.distinctMembers)
                    hostBuf.personMask[p] = 1;
            }

            dynSched.commit(s_group, hostBuf.distinctMembers.size() * sizeof(VID));

            // Step 2: Projection (count messages in top forums per person)
            auto s_proj = dynSched.decideNext();
            Backend projBackend = s_proj.backend;

            if (hostBuf.distinctMembers.empty())
            {
                hostBuf.personCounts.clear();
            }
            else if (projBackend == Backend::GPU)
            {
                if (s_proj.waitBeforeExecute && s_proj.waitFn)
                    s_proj.waitFn();

                auto postHandle = streams.next();
                auto cmtHandle = streams.next();
                auto postStream = postHandle.stream;
                auto cmtStream = cmtHandle.stream;
                uint32_t personCount = distinctOnDevice ? gpuBuf.distinctMembers.size() : static_cast<uint32_t>(hostBuf.distinctMembers.size());

                if (!distinctOnDevice)
                {
                    gpuBuf.distinctMembers.copyFromHost(hostBuf.distinctMembers, postStream);
                }

                gpuBuf.postCounts.resize(personCount, postStream);
                gpuBuf.cmtCounts.resize(personCount, cmtStream);

                gpuBuf.forumMask.copyFromHost(hostBuf.forumMask.data, static_cast<uint32_t>(forumNum), postStream);

                auto readyEvent = streams.record_event(postHandle);
                streams.wait_on(cmtHandle, readyEvent);

                auto postFilter = [mask = gpuBuf.forumMask.data,
                                   mapping = gpuStage.postForum.data] __device__(uint32_t postVid)
                {
                    return mask[mapping[postVid]] != 0;
                };

                auto cmtFilter = [mask = gpuBuf.forumMask.data,
                                  mapping = gpuStage.cmtForum.data] __device__(uint32_t cmtVid)
                {
                    return mask[mapping[cmtVid]] != 0;
                };

                GPU::TraversalCount<VID>(gpuStage.personPost, gpuBuf.distinctMembers, postFilter, gpuBuf.postCounts, postStream);
                GPU::TraversalCount<VID>(gpuStage.personCmt, gpuBuf.distinctMembers, cmtFilter, gpuBuf.cmtCounts, cmtStream);

                auto postDone = streams.record_event(postHandle);
                auto cmtDone = streams.record_event(cmtHandle);
                streams.wait_on(defaultHandle, postDone);
                streams.wait_on(defaultHandle, cmtDone);

                auto stream = defaultStream;
                GPU::Projection<PersonCount>(
                    personCount,
                    GPU::makeSelector([persons = gpuBuf.distinctMembers.data,
                                       pCnt = gpuBuf.postCounts.data,
                                       cCnt = gpuBuf.cmtCounts.data,
                                       ids = gpuStage.personIds.data] __device__(uint32_t idx)
                                      { return PersonCount{
                                            ids[persons[idx]],
                                            persons[idx],
                                            pCnt[idx] + cCnt[idx]}; }),
                    gpuBuf.personCounts,
                    stream);

                gpuBuf.personCounts.copyToHost(hostBuf.personCounts, stream);
                cudaStreamSynchronize(stream);
                countsOnDevice = gpuBuf.personCounts.size() > 0;
            }
            else
            {
                if (!distinctOnHost)
                {
                    gpuBuf.distinctMembers.copyToHost(hostBuf.distinctMembers, defaultStream);
                    cudaStreamSynchronize(defaultStream);
                }

                auto postFilter = [&](uint32_t postVid)
                { return hostBuf.forumMask[postForum[postVid]] != 0; };
                auto cmtFilter = [&](uint32_t cmtVid)
                { return hostBuf.forumMask[cmtForum[cmtVid]] != 0; };
                auto srcFilter = [&](uint32_t p)
                { return hostBuf.personMask[p] != 0; };

                hostBuf.postCounts = CPU::TraversalCount(
                    personPost,
                    0, static_cast<uint32_t>(personNum),
                    srcFilter,
                    postFilter,
                    personPost.value.size());

                hostBuf.cmtCounts = CPU::TraversalCount(
                    personCmt,
                    0, static_cast<uint32_t>(personNum),
                    srcFilter,
                    cmtFilter,
                    personCmt.value.size());

                hostBuf.personCounts = CPU::Projection<PersonCount>(
                    static_cast<uint32_t>(hostBuf.distinctMembers.size()),
                    [&](uint32_t idx)
                    {
                        VID p = hostBuf.distinctMembers[idx];
                        return PersonCount{
                            person.id[p],
                            p,
                            static_cast<uint32_t>(hostBuf.postCounts[p] + hostBuf.cmtCounts[p])};
                    });
            }

            dynSched.commit(s_proj, hostBuf.personCounts.size() * sizeof(PersonCount));

            // Step 3: TopK creators
            auto s_topk = dynSched.decideNext();
            Backend topkBackend = s_topk.backend;
            uint32_t topkK = static_cast<uint32_t>(std::min<size_t>(LIMIT, hostBuf.personCounts.size()));

            if (hostBuf.personCounts.empty())
            {
                topPersons.clear();
            }
            else if (topkBackend == Backend::GPU && topkK > 0)
            {
                auto stream = defaultStream;
                if (!countsOnDevice)
                {
                    gpuBuf.personCounts.copyFromHost(hostBuf.personCounts, stream);
                }

                auto d_top = GPU::TopK(gpuBuf.personCounts, topkK, stream);
                d_top.copyToHost(topPersons, stream);
                cudaStreamSynchronize(stream);
                d_top.free(stream);
            }
            else
            {
                topPersons = CPU::TopK(hostBuf.personCounts, topkK);
            }

            dynSched.commit(s_topk, topPersons.size() * sizeof(PersonCount));

            // Materialize Results
            results = CPU::Projection<Result>(
                static_cast<uint32_t>(topPersons.size()),
                [&](uint32_t i) -> Result
                {
                    const auto &pc = topPersons[i];
                    return Result{
                        pc.personId,
                        person.firstName.getStr(pc.personVid),
                        person.lastName.getStr(pc.personVid),
                        person.creationDate[pc.personVid],
                        pc.messageCount};
                });

            printParam(pi, param);
            printResults(results);
        }

        double comp_time_end = timestamp();
        return (comp_time_end - comp_time_start) - mem_time;
    }

    double hybrid_exec(const Config &cfg, GLAP::Hybrid::Scheduler &scheduler, BI::Graph &graph, std::vector<Param> &params)
    {
        Runtime runtime;
        initRuntime(cfg, graph, runtime);
        double elapsed = hybrid_exec(cfg, scheduler, graph, params, runtime);
        releaseRuntime(runtime);
        return elapsed;
    }

} // namespace BI4
