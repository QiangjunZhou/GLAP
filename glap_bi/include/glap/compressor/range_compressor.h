#pragma once
#include "normalized_compression_input.h"

namespace BI
{

    struct CompressionVertexPlan
    {
        CompressionLabel label;
        IDVec ordered_ids;
        ID2VIDMap id_to_vid;

        VID size() const
        {
            return ordered_ids.size();
        }
    };

    struct CompressionRelationPlan
    {
        CompressionRelationSpec spec;
        RangeIndex range_index;
        std::vector<uint32_t> range_run_offset = {0};
        RangePairVec range_runs;
        EdgePack fallback_edges;
        bool has_range_index = false;
        bool has_range_runs = false;
        bool has_fallback_edges = false;
    };

    struct CompressionPlan
    {
        CompressionSchema schema;
        std::map<CompressionLabel, CompressionVertexPlan> vertices;
        std::vector<CompressionRelationPlan> relations;
        std::vector<std::string> warnings;

        const CompressionVertexPlan *findVertexPlan(const CompressionLabel label) const
        {
            auto it = vertices.find(label);
            if (it == vertices.end())
            {
                return nullptr;
            }
            return &it->second;
        }

        CompressionVertexPlan *findVertexPlan(const CompressionLabel label)
        {
            auto it = vertices.find(label);
            if (it == vertices.end())
            {
                return nullptr;
            }
            return &it->second;
        }

        const CompressionRelationPlan *findRelationPlan(const std::string &name) const
        {
            for (const auto &relation : relations)
            {
                if (relation.spec.name == name)
                {
                    return &relation;
                }
            }
            return nullptr;
        }
    };

    struct CommentCompressionInput
    {
        IDVec post_root_ids;
        const replyOfPostMap *reply_of_post_map = nullptr;
        const replyOfCommentMap *reply_of_comment_map = nullptr;
    };

    struct CommentCompressionPlan
    {
        IDVec ordered_comment_ids;
        ID2VIDMap id_to_vid;
        VIDVec comment_forum;
        RangeNumMap post_comment;
        RangeNumMap comment_sub_comment;
    };

    struct InterestCompressionPlan
    {
        EdgePack interest_by;
    };

    struct StudyAtCompressionPlan
    {
        EdgeUintPack univ_students;
    };

    struct WorkAtCompressionPlan
    {
        EdgePack comp_workers;
    };

    struct ForumMemberCompressionPlan
    {
        EdgeDatePack forum_person;
    };

    struct ForumTagCompressionPlan
    {
        EdgePack tagged_forum;
    };

    struct MessageCreatorCompressionPlan
    {
        VIDVec msg_creator;
        EdgePack person_msg;
    };

    struct MessageTagCompressionPlan
    {
        EdgePack msg_tag;
        EdgePack tagged_msg;
        uint32_t max_msg_tag_num = 0;
        uint32_t max_tagged_msg_num = 0;
    };

    struct MessageLikesCompressionPlan
    {
        EdgeDatePack likes_msg;
        EdgeDatePack msg_likers;
    };

    struct MessageLocationCompressionPlan
    {
        EdgePack country_msg;
    };

    class RangeCompressor
    {
    private:
        static RangePairVec buildRangeRuns(const VIDVec &vids)
        {
            RangePairVec runs;
            if (vids.empty())
            {
                return runs;
            }

            VIDVec sorted_vids = vids;
            std::sort(sorted_vids.begin(), sorted_vids.end());
            sorted_vids.erase(std::unique(sorted_vids.begin(), sorted_vids.end()), sorted_vids.end());

            VID run_start = sorted_vids.front();
            VID run_end = run_start + 1;
            for (size_t i = 1; i < sorted_vids.size(); ++i)
            {
                if (sorted_vids[i] == run_end)
                {
                    ++run_end;
                    continue;
                }
                runs.push_back({run_start, run_end});
                run_start = sorted_vids[i];
                run_end = run_start + 1;
            }
            runs.push_back({run_start, run_end});
            return runs;
        }

        static void addRangeRuns(CompressionRelationPlan &relation_plan, const RangePairVec &runs)
        {
            relation_plan.range_runs.insert(relation_plan.range_runs.end(), runs.begin(), runs.end());
            relation_plan.range_run_offset.emplace_back(relation_plan.range_runs.size());
        }

        static bool containsId(const ID2VIDMap &id_to_vid, const ID id)
        {
            return id_to_vid.find(id) != id_to_vid.end();
        }

        static void appendVertex(CompressionVertexPlan &vertex_plan, CompressionPlan &plan, const ID id)
        {
            if (containsId(vertex_plan.id_to_vid, id))
            {
                plan.warnings.emplace_back(
                    "Duplicate vertex ID " + std::to_string(id) + " for label " + toString(vertex_plan.label) + " ignored.");
                return;
            }

            vertex_plan.id_to_vid[id] = vertex_plan.ordered_ids.size();
            vertex_plan.ordered_ids.emplace_back(id);
        }

        static CompressionPlan initializePlan(const CompressionSchema &schema)
        {
            CompressionPlan plan;
            plan.schema = schema;

            for (const auto label : schema.label_order)
            {
                CompressionVertexPlan vertex_plan;
                vertex_plan.label = label;
                plan.vertices.emplace(label, std::move(vertex_plan));
            }

            return plan;
        }

        static void buildVertexOrder(
            const NormalizedCompressionInput &input,
            CompressionPlan &plan)
        {
            auto *root_plan = plan.findVertexPlan(plan.schema.root.label);
            if (root_plan == nullptr)
            {
                plan.warnings.emplace_back("Root vertex plan is missing.");
                return;
            }

            IDVec root_ids = input.collect_root_ids != nullptr ? input.collect_root_ids(plan.schema.root) : IDVec();
            for (const auto root_id : root_ids)
            {
                appendVertex(*root_plan, plan, root_id);
            }

            for (const auto &relation : plan.schema.relations)
            {
                if (!relation.drivesChildOrder())
                {
                    continue;
                }

                auto *parent_plan = plan.findVertexPlan(relation.parent);
                auto *child_plan = plan.findVertexPlan(relation.child);
                if (parent_plan == nullptr || child_plan == nullptr)
                {
                    plan.warnings.emplace_back(
                        "Missing vertex plan when ordering relation " + std::string(relation.name) + ".");
                    continue;
                }

                for (size_t parent_idx = 0; parent_idx < parent_plan->ordered_ids.size(); ++parent_idx)
                {
                    const auto parent_id = parent_plan->ordered_ids[parent_idx];
                    IDVec child_ids = input.collect_child_ids != nullptr ? input.collect_child_ids(relation, parent_id) : IDVec();
                    for (const auto child_id : child_ids)
                    {
                        appendVertex(*child_plan, plan, child_id);
                    }
                }
            }

            if (input.collect_all_vertex_ids != nullptr)
            {
                for (const auto label : plan.schema.label_order)
                {
                    auto *vertex_plan = plan.findVertexPlan(label);
                    if (vertex_plan == nullptr)
                    {
                        continue;
                    }
                    IDVec all_ids = input.collect_all_vertex_ids(label);
                    for (const auto id : all_ids)
                    {
                        appendVertex(*vertex_plan, plan, id);
                    }
                }
            }
        }

        static CompressionRelationPlan buildRelationIndex(
            const NormalizedCompressionInput &input,
            const CompressionRelationSpec &relation)
        {
            CompressionRelationPlan relation_plan;
            relation_plan.spec = relation;
            return relation_plan;
        }

        static void buildRelationIndexes(
            const NormalizedCompressionInput &input,
            CompressionPlan &plan)
        {
            for (const auto &relation : plan.schema.relations)
            {
                auto *parent_plan = plan.findVertexPlan(relation.parent);
                auto *child_plan = plan.findVertexPlan(relation.child);
                CompressionRelationPlan relation_plan;
                relation_plan.spec = relation;

                if (relation.drivesChildOrder() && relation.index_kind == CompressionIndexKind::RangeIndex)
                {
                    relation_plan.has_range_index = true;
                }
                if (relation.graph_fallback_index != nullptr || relation.index_kind == CompressionIndexKind::EdgePack)
                {
                    relation_plan.has_fallback_edges = true;
                }

                if (parent_plan == nullptr || child_plan == nullptr)
                {
                    plan.warnings.emplace_back(
                        "Missing vertex plan when building relation index " + std::string(relation.name) + ".");
                    plan.relations.emplace_back(std::move(relation_plan));
                    continue;
                }

                VID expected_next_vid = 0;
                for (const auto parent_id : parent_plan->ordered_ids)
                {
                    IDVec child_ids = input.collect_child_ids != nullptr ? input.collect_child_ids(relation, parent_id) : IDVec();
                    VIDVec child_vids;
                    child_vids.reserve(child_ids.size());

                    for (const auto child_id : child_ids)
                    {
                        auto it = child_plan->id_to_vid.find(child_id);
                        if (it == child_plan->id_to_vid.end())
                        {
                            plan.warnings.emplace_back(
                                "Child ID " + std::to_string(child_id) + " is not present in ordered label " +
                                toString(relation.child) + " while building relation " + relation.name + ".");
                            continue;
                        }
                        child_vids.emplace_back(it->second);
                    }

                    RangePairVec runs = buildRangeRuns(child_vids);
                    if (runs.size() > 1)
                    {
                        relation_plan.has_range_runs = true;
                    }
                    addRangeRuns(relation_plan, runs);

                    if (relation_plan.has_range_index)
                    {
                        if (!child_vids.empty() && child_vids.front() != expected_next_vid)
                        {
                            plan.warnings.emplace_back(
                                "Relation " + std::string(relation.name) + " is not fully aligned as a single range per parent.");
                            relation_plan.has_range_index = false;
                            relation_plan.range_index = RangeIndex();
                        }
                        else
                        {
                            expected_next_vid += child_vids.size();
                            relation_plan.range_index.addValue(expected_next_vid);
                        }
                    }

                    if (relation_plan.has_fallback_edges)
                    {
                        relation_plan.fallback_edges.addValue(child_vids);
                    }
                }

                plan.relations.emplace_back(std::move(relation_plan));
            }
        }

        static CompressionPlan buildPlan(const CompressionSchema &schema, const NormalizedCompressionInput &input)
        {
            CompressionPlan plan = initializePlan(schema);
            buildVertexOrder(input, plan);
            buildRelationIndexes(input, plan);
            return plan;
        }

    public:
        static CompressionPlan buildVertexOrder(const CompressionSchema &schema, const NormalizedCompressionInput &input)
        {
            CompressionPlan plan = initializePlan(schema);
            buildVertexOrder(input, plan);
            return plan;
        }

        static void buildRelationIndex(const NormalizedCompressionInput &input, CompressionPlan &plan)
        {
            plan.relations.clear();
            buildRelationIndexes(input, plan);
        }

    public:
        static CompressionPlan plan(const CompressionSchema &schema, const NormalizedCompressionInput &input)
        {
            return buildPlan(schema, input);
        }

        static CompressionPlan plan(const CompressionSchema &schema, const PlaceOrgPersonCompressionInput &input)
        {
            return buildPlan(schema, makeNormalizedCompressionInput(input));
        }

        static CompressionPlan plan(const CompressionSchema &schema, const TagClassTagCompressionInput &input)
        {
            return buildPlan(schema, makeNormalizedCompressionInput(input));
        }

        static CompressionPlan plan(const CompressionSchema &schema, const ForumPostCompressionInput &input)
        {
            return buildPlan(schema, makeNormalizedCompressionInput(input));
        }

        static CommentCompressionPlan planComment(
            const IDVec &post_ids,
            const VIDVec &post_forum,
            const replyOfPostMap &reply_of_post_map,
            const replyOfCommentMap &reply_of_comment_map)
        {
            CommentCompressionPlan plan;
            size_t discovered_comment_count = 0;

            for (VID post_vid = 0; post_vid < post_ids.size(); ++post_vid)
            {
                const auto &post_id = post_ids[post_vid];
                replyOfAttr direct_comments;
                if (!getHashMapValue(reply_of_post_map, post_id, direct_comments))
                {
                    continue;
                }

                discovered_comment_count += direct_comments.CommentId.size();
                std::queue<ID> queue;
                for (const auto comment_id : direct_comments.CommentId)
                {
                    queue.push(comment_id);
                }

                while (!queue.empty())
                {
                    ID comment_id = queue.front();
                    queue.pop();

                    plan.id_to_vid[comment_id] = plan.ordered_comment_ids.size();
                    plan.ordered_comment_ids.emplace_back(comment_id);
                    plan.comment_forum.emplace_back(post_forum[post_vid]);

                    replyOfAttr sub_comments;
                    if (getHashMapValue(reply_of_comment_map, comment_id, sub_comments))
                    {
                        for (const auto sub_comment_id : sub_comments.CommentId)
                        {
                            queue.push(sub_comment_id);
                        }
                        plan.comment_sub_comment.addMap(
                            plan.id_to_vid[comment_id],
                            discovered_comment_count,
                            sub_comments.CommentId.size());
                        discovered_comment_count += sub_comments.CommentId.size();
                    }
                }

                plan.post_comment.addMap(
                    post_vid,
                    plan.ordered_comment_ids.size(),
                    direct_comments.CommentId.size());
            }

            return plan;
        }

        static InterestCompressionPlan planHasInterest(
            const IDVec &tag_ids,
            const ID2VIDMap &person_id_to_vid,
            const hasInterestMap &has_interest_map)
        {
            InterestCompressionPlan plan;
            for (const auto tag_id : tag_ids)
            {
                hasInterestAttr attr;
                VIDVec person_vids;
                if (getHashMapValue(has_interest_map, tag_id, attr))
                {
                    person_vids.reserve(attr.PersonId.size());
                    for (const auto person_id : attr.PersonId)
                    {
                        person_vids.emplace_back(person_id_to_vid.at(person_id));
                    }
                }
                plan.interest_by.addValue(person_vids);
            }
            return plan;
        }

        static StudyAtCompressionPlan planStudyAt(
            const IDVec &university_ids,
            const ID2VIDMap &person_id_to_vid,
            const univStuMap &study_at_map)
        {
            StudyAtCompressionPlan plan;
            for (const auto university_id : university_ids)
            {
                univStuAttr attr;
                VIDVec person_vids;
                std::vector<uint32_t> class_years;
                if (getHashMapValue(study_at_map, university_id, attr))
                {
                    person_vids.reserve(attr.PersonId.size());
                    class_years.reserve(attr.classYear.size());
                    for (size_t i = 0; i < attr.PersonId.size(); ++i)
                    {
                        person_vids.emplace_back(person_id_to_vid.at(attr.PersonId[i]));
                        class_years.emplace_back(attr.classYear[i]);
                    }
                }
                plan.univ_students.addValue(person_vids, class_years);
            }
            return plan;
        }

        static WorkAtCompressionPlan planWorkAt(
            const IDVec &company_ids,
            const ID2VIDMap &person_id_to_vid,
            const compWorkerMap &work_at_map)
        {
            WorkAtCompressionPlan plan;
            for (const auto company_id : company_ids)
            {
                compWorkerAttr attr;
                VIDVec person_vids;
                if (getHashMapValue(work_at_map, company_id, attr))
                {
                    person_vids.reserve(attr.PersonId.size());
                    for (const auto person_id : attr.PersonId)
                    {
                        person_vids.emplace_back(person_id_to_vid.at(person_id));
                    }
                }
                plan.comp_workers.addValue(person_vids);
            }
            return plan;
        }

        static ForumMemberCompressionPlan planForumMembers(
            const IDVec &forum_ids,
            const ID2VIDMap &person_id_to_vid,
            const hasMemberMap &has_member_map)
        {
            ForumMemberCompressionPlan plan;
            for (const auto forum_id : forum_ids)
            {
                hasMemberAttr attr;
                VIDVec person_vids;
                DateTimeVec creation_dates;
                if (getHashMapValue(has_member_map, forum_id, attr))
                {
                    person_vids.reserve(attr.PersonId.size());
                    creation_dates.reserve(attr.creationDate.size());
                    for (size_t i = 0; i < attr.PersonId.size(); ++i)
                    {
                        person_vids.emplace_back(person_id_to_vid.at(attr.PersonId[i]));
                        creation_dates.emplace_back(attr.creationDate[i]);
                    }
                }
                plan.forum_person.addValue(person_vids, creation_dates);
            }
            return plan;
        }

        static ForumTagCompressionPlan planForumTags(
            const IDVec &tag_ids,
            const ID2VIDMap &forum_id_to_vid,
            const taggedForumMap &tagged_forum_map)
        {
            ForumTagCompressionPlan plan;
            for (const auto tag_id : tag_ids)
            {
                taggedForumAttr attr;
                VIDVec forum_vids;
                if (getHashMapValue(tagged_forum_map, tag_id, attr))
                {
                    forum_vids.reserve(attr.ForumId.size());
                    for (const auto forum_id : attr.ForumId)
                    {
                        forum_vids.emplace_back(forum_id_to_vid.at(forum_id));
                    }
                }
                plan.tagged_forum.addValue(forum_vids);
            }
            return plan;
        }

        static MessageCreatorCompressionPlan planMessageCreator(
            const IDVec &person_ids,
            const IDVec &msg_ids,
            const ID2VIDMap &msg_id_to_vid,
            const createMap &create_map)
        {
            MessageCreatorCompressionPlan plan;
            plan.msg_creator.resize(msg_ids.size());

            for (VID person_vid = 0; person_vid < person_ids.size(); ++person_vid)
            {
                hasCreatorAttr attr;
                VIDVec msg_vids;
                if (getHashMapValue(create_map, person_ids[person_vid], attr))
                {
                    msg_vids.reserve(attr.MsgId.size());
                    for (const auto msg_id : attr.MsgId)
                    {
                        const VID msg_vid = msg_id_to_vid.at(msg_id);
                        msg_vids.emplace_back(msg_vid);
                        plan.msg_creator[msg_vid] = person_vid;
                    }
                    std::sort(msg_vids.begin(), msg_vids.end());
                }
                plan.person_msg.addValue(msg_vids);
            }

            return plan;
        }

        static MessageTagCompressionPlan planMessageTags(
            const IDVec &msg_ids,
            const IDVec &tag_ids,
            const ID2VIDMap &msg_id_to_vid,
            const ID2VIDMap &tag_id_to_vid,
            const msgHasTagMap &msg_has_tag_map,
            const taggedMsgMap &tagged_msg_map)
        {
            MessageTagCompressionPlan plan;

            for (const auto msg_id : msg_ids)
            {
                hasTagAttr attr;
                VIDVec tag_vids;
                if (getHashMapValue(msg_has_tag_map, msg_id, attr))
                {
                    tag_vids.reserve(attr.TagId.size());
                    for (const auto tag_id : attr.TagId)
                    {
                        tag_vids.emplace_back(tag_id_to_vid.at(tag_id));
                    }
                    std::sort(tag_vids.begin(), tag_vids.end());
                }
                plan.msg_tag.addValue(tag_vids);
                plan.max_msg_tag_num = std::max(plan.max_msg_tag_num, static_cast<uint32_t>(tag_vids.size()));
            }

            for (const auto tag_id : tag_ids)
            {
                taggedMsgAttr attr;
                VIDVec msg_vids;
                if (getHashMapValue(tagged_msg_map, tag_id, attr))
                {
                    msg_vids.reserve(attr.MsgId.size());
                    for (const auto msg_id : attr.MsgId)
                    {
                        msg_vids.emplace_back(msg_id_to_vid.at(msg_id));
                    }
                    std::sort(msg_vids.begin(), msg_vids.end());
                }
                plan.tagged_msg.addValue(msg_vids);
                plan.max_tagged_msg_num = std::max(plan.max_tagged_msg_num, static_cast<uint32_t>(msg_vids.size()));
            }

            return plan;
        }

        static MessageLikesCompressionPlan planMessageLikes(
            const IDVec &person_ids,
            const IDVec &msg_ids,
            const ID2VIDMap &person_id_to_vid,
            const ID2VIDMap &msg_id_to_vid,
            const likesMap &likes_map,
            const likersMap &likers_map)
        {
            MessageLikesCompressionPlan plan;

            for (const auto person_id : person_ids)
            {
                likesAttr attr;
                VIDVec msg_vids;
                DateTimeVec creation_dates;
                if (getHashMapValue(likes_map, person_id, attr))
                {
                    msg_vids.reserve(attr.MsgId.size());
                    creation_dates.reserve(attr.creationDate.size());
                    for (size_t i = 0; i < attr.MsgId.size(); ++i)
                    {
                        msg_vids.emplace_back(msg_id_to_vid.at(attr.MsgId[i]));
                        creation_dates.emplace_back(attr.creationDate[i]);
                    }
                }
                plan.likes_msg.addValue(msg_vids, creation_dates);
            }

            for (const auto msg_id : msg_ids)
            {
                likersAttr attr;
                VIDVec person_vids;
                DateTimeVec creation_dates;
                if (getHashMapValue(likers_map, msg_id, attr))
                {
                    person_vids.reserve(attr.PersonId.size());
                    creation_dates.reserve(attr.creationDate.size());
                    for (size_t i = 0; i < attr.PersonId.size(); ++i)
                    {
                        person_vids.emplace_back(person_id_to_vid.at(attr.PersonId[i]));
                        creation_dates.emplace_back(attr.creationDate[i]);
                    }
                }
                plan.msg_likers.addValue(person_vids, creation_dates);
            }

            return plan;
        }

        static MessageLocationCompressionPlan planMessageLocations(
            const IDVec &country_ids,
            const ID2VIDMap &msg_id_to_vid,
            const msgInCountryMap &msg_in_country_map)
        {
            MessageLocationCompressionPlan plan;
            for (const auto country_id : country_ids)
            {
                msgInCountryAttr attr;
                VIDVec msg_vids;
                if (getHashMapValue(msg_in_country_map, country_id, attr))
                {
                    msg_vids.reserve(attr.MsgId.size());
                    for (const auto msg_id : attr.MsgId)
                    {
                        msg_vids.emplace_back(msg_id_to_vid.at(msg_id));
                    }
                }
                plan.country_msg.addValue(msg_vids);
            }
            return plan;
        }
    };

} // namespace BI
