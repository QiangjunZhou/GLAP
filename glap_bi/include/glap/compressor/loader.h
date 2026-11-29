#pragma once
#include "graph.h"
#include "ingestion_metrics.h"

namespace BI
{

    using GraphLoaderFn = bool (*)(const std::string &, Graph &);

    struct GraphLoadStep
    {
        const char *name;
        GraphLoaderFn loader;
    };

    inline bool runLoadStep(const std::string &path, Graph &graph, const GraphLoadStep &step)
    {
        if (step.loader == nullptr)
        {
            return false;
        }
        return step.loader(path, graph);
    }

    inline std::string makeInitialSnapshotPath(const std::string &sf)
    {
        return "dataset/ldbc/bi" + sf + "/composite-projected-fk/initial_snapshot/";
    }

    // Main Graph serialization
    void Graph::save(const std::string &path) const
    {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs)
            throw std::runtime_error("Failed to open file: " + path);
        // Surface write and close failures, including a full output filesystem.
        ofs.exceptions(std::ios::failbit | std::ios::badbit);
        {
            boost::archive::binary_oarchive oa(ofs);
            oa << *this;
        }
        ofs.close();
    }

    bool Graph::load(const std::string &path)
    {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs)
            throw std::runtime_error("Failed to open file: " + path);
        boost::archive::binary_iarchive ia(ifs);
        ia >> *this;
        return true;
    }

    /* -------------- Load Graph -------------- */
    bool loadPlaceOrgPerson(const std::string &path, Graph &graph);
    bool loadForumPost(const std::string &path, Graph &graph);
    bool loadTagClass(const std::string &path, Graph &graph);
    bool loadTag(const std::string &path, Graph &graph);
    bool loadKnows(const std::string &path, Graph &graph);
    bool loadHasInterest(const std::string &path, Graph &graph);
    bool loadStudyAt(const std::string &path, Graph &graph);
    bool loadWorkAt(const std::string &path, Graph &graph);
    bool loadHasMember(const std::string &path, Graph &graph);
    bool loadForumTag(const std::string &path, Graph &graph);
    bool loadComment(const std::string &path, Graph &graph);
    bool loadPostCreator(const std::string &path, Graph &graph);
    bool loadCommentCreator(const std::string &path, Graph &graph);
    bool loadPostTag(const std::string &path, Graph &graph);
    bool loadCommentTag(const std::string &path, Graph &graph);
    bool loadLikesPost(const std::string &path, Graph &graph);
    bool loadLikesComment(const std::string &path, Graph &graph);
    bool loadPostLocation(const std::string &path, Graph &graph);
    bool loadCommentLocation(const std::string &path, Graph &graph);

    inline uint64_t rangeEntryCount(const RangeIndex &range)
    {
        if (range.offset.empty())
        {
            return 0;
        }
        return static_cast<uint64_t>(range.offset.back()) - static_cast<uint64_t>(range.offset.front());
    }

    inline uint64_t graphVertexCount(const Graph &graph)
    {
        return static_cast<uint64_t>(graph.continent.id.size()) +
               static_cast<uint64_t>(graph.country.id.size()) +
               static_cast<uint64_t>(graph.city.id.size()) +
               static_cast<uint64_t>(graph.company.id.size()) +
               static_cast<uint64_t>(graph.university.id.size()) +
               static_cast<uint64_t>(graph.tagClass.id.size()) +
               static_cast<uint64_t>(graph.tag.id.size()) +
               static_cast<uint64_t>(graph.person.id.size()) +
               static_cast<uint64_t>(graph.forum.id.size()) +
               static_cast<uint64_t>(graph.post.id.size()) +
               static_cast<uint64_t>(graph.comment.id.size());
    }

    inline uint64_t graphEdgeCount(const Graph &graph)
    {
        uint64_t subclass_edges = 0;
        for (const auto &entry : graph.subTagClassMap)
        {
            subclass_edges += entry.second.size();
        }

        return rangeEntryCount(graph.contCountry) +
               static_cast<uint64_t>(graph.cntyCityNaive.value.size()) +
               rangeEntryCount(graph.cntyCompany) +
               rangeEntryCount(graph.cityUniv) +
               static_cast<uint64_t>(graph.cityPersonNaive.value.size()) +
               subclass_edges +
               static_cast<uint64_t>(graph.tagClassTagNaive.value.size()) +
               static_cast<uint64_t>(graph.knowsLg.value.size()) +
               static_cast<uint64_t>(graph.knowsSm.value.size()) +
               static_cast<uint64_t>(graph.interestBy.value.size()) +
               static_cast<uint64_t>(graph.univStudents.value.size()) +
               static_cast<uint64_t>(graph.compWorkers.value.size()) +
               static_cast<uint64_t>(graph.perModForumNaive.value.size()) +
               static_cast<uint64_t>(graph.forumPerson.value.size()) +
               static_cast<uint64_t>(graph.taggedForum.value.size()) +
               static_cast<uint64_t>(graph.forumPostNaive.value.size()) +
               static_cast<uint64_t>(graph.comment.id.size()) +
               static_cast<uint64_t>(graph.postCreator.size()) +
               static_cast<uint64_t>(graph.cmtCreator.size()) +
               static_cast<uint64_t>(graph.postTag.value.size()) +
               static_cast<uint64_t>(graph.cmtTag.value.size()) +
               static_cast<uint64_t>(graph.likesPost.value.size()) +
               static_cast<uint64_t>(graph.likesCmt.value.size()) +
               static_cast<uint64_t>(graph.cntyPost.value.size()) +
               static_cast<uint64_t>(graph.cntyCmt.value.size());
    }

    inline bool loadGraphSteps(const std::string &sf, Graph &graph)
    {
        const std::string filepath_init = makeInitialSnapshotPath(sf);

        const std::vector<GraphLoadStep> steps = {
            {"PlaceOrgPerson", loadPlaceOrgPerson},
            {"TagClass", loadTagClass},
            {"Tag", loadTag},
            {"Knows", loadKnows},
            {"HasInterest", loadHasInterest},
            {"StudyAt", loadStudyAt},
            {"WorkAt", loadWorkAt},
            {"ForumPost", loadForumPost},
            {"HasMember", loadHasMember},
            {"ForumTag", loadForumTag},
            {"Comment", loadComment},
            {"PostTag", loadPostTag},
            {"CommentTag", loadCommentTag},
            {"PostCreator", loadPostCreator},
            {"CommentCreator", loadCommentCreator},
            {"LikesPost", loadLikesPost},
            {"LikesComment", loadLikesComment},
            {"PostLocation", loadPostLocation},
            {"CommentLocation", loadCommentLocation}};

        for (const auto &step : steps)
        {
            if (!runLoadStep(filepath_init, graph, step))
            {
                return false;
            }
        }

        return true;
    }

    bool loadGraph(std::string sf, Graph &graph)
    {
        return loadGraphSteps(sf, graph);
    }

    inline bool loadGraphFromCsv(const std::string &sf,
                                 Graph &graph,
                                 const LoadMode mode,
                                 GraphLoadMetrics &metrics,
                                 const CsvHeaderMode csv_header_mode = CsvHeaderMode::Auto)
    {
        metrics = GraphLoadMetrics{};
        GraphLoadContext context{mode, &metrics, csv_header_mode};
        ScopedGraphLoadContext scoped_context(context);

        const auto total_start = std::chrono::steady_clock::now();
        auto finish_metrics = [&]()
        {
            metrics.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - total_start).count();
            metrics.other_ingestion_s = metrics.total_s - metrics.csv_parse_s - metrics.range_build_s;
            if (metrics.other_ingestion_s < 0.0 && metrics.other_ingestion_s > -1e-9)
            {
                metrics.other_ingestion_s = 0.0;
            }
        };

        try
        {
            const bool ok = loadGraphSteps(sf, graph);
            if (ok)
            {
                graph.countNum();
                metrics.vertex_count = graphVertexCount(graph);
                metrics.edge_count = graphEdgeCount(graph);
            }
            finish_metrics();
            return ok;
        }
        catch (...)
        {
            finish_metrics();
            throw;
        }
    }

    inline bool loadGraphAuto(const std::string &sf, Graph &graph)
    {
        print_init(sf);
        std::string bin_path = "dataset/ldbc/bi" + sf + "/graph.bin";
        bool ok = false;
        // If binary file exists, load from it
        if (std::filesystem::exists(bin_path))
        {
            printf("Loading graph from cache: %s\n", bin_path.c_str());
            ok = graph.load(bin_path);
        }
        else
        {
            // Else load from CSV and serialize
            ok = loadGraph(sf, graph);
            if (ok)
            {
                graph.save(bin_path);
                printf("Graph cached: %s\n", bin_path.c_str());
            }
        }
        graph.countNum();
        printf("Graph loaded!\n");

        // // Pin host memory for CUDA async transfers
        // if (ok && !graph.pinHostMemory())
        // {
        //     printf("Warning: Failed to pin host memory for GPU async transfers\n");
        // }

        return ok;
    }

    // load graph with timing
    bool loadGraphWithTime(std::string sf, Graph &graph)
    {
        double time_start = timestamp();
        bool ret = loadGraphAuto(sf, graph);
        double time_end = timestamp();
        printf("Loading time: %.3f s\n", time_end - time_start);
        return ret;
    }

} // namespace BI
