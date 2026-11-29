#pragma once
#include "compression_schema.h"

namespace BI
{

    struct NormalizedCompressionInput
    {
        std::function<IDVec(const CompressionRootSpec &)> collect_root_ids;
        std::function<IDVec(const CompressionRelationSpec &, ID)> collect_child_ids;
        std::function<bool(CompressionLabel, ID)> contains_vertex;
        std::function<IDVec(CompressionLabel)> collect_all_vertex_ids;
    };

    struct PlaceOrgPersonCompressionInput
    {
        const PlaceMap *place_map = nullptr;
        const isPartOfMap *place_is_part_of_map = nullptr;
        const OrgMap *org_map = nullptr;
        const orgLocatedInMap *org_is_located_in_map = nullptr;
        const PersonMap *person_map = nullptr;
        const isLocatedInMap *person_is_located_in_map = nullptr;
        const univStuMap *study_at_map = nullptr;
        const compWorkerMap *work_at_map = nullptr;
    };

    struct TagClassTagCompressionInput
    {
        const TagClassMap *tag_class_map = nullptr;
        const TagMap *tag_map = nullptr;
        const hasTypeMap *has_type_map = nullptr;
    };

    struct ForumPostCompressionInput
    {
        IDVec person_root_ids;
        const ForumMap *forum_map = nullptr;
        const hasModeratorMap *has_moderator_map = nullptr;
        const PostMap *post_map = nullptr;
        const containerOfMap *container_of_map = nullptr;
    };

    inline void sortIdsByOrder(IDVec &ids, const CompressionOrder order)
    {
        switch (order)
        {
        case CompressionOrder::InputOrder:
            break;
        case CompressionOrder::RawIdAscending:
            std::sort(ids.begin(), ids.end());
            break;
        }
    }

    inline bool matchesPlaceLabel(const PlaceMap &place_map, const ID id, const CompressionLabel label)
    {
        auto it = place_map.find(id);
        if (it == place_map.end())
        {
            return false;
        }

        switch (label)
        {
        case CompressionLabel::Continent:
            return it->second.type == Continent;
        case CompressionLabel::Country:
            return it->second.type == Country;
        case CompressionLabel::City:
            return it->second.type == City;
        default:
            return false;
        }
    }

    inline bool matchesOrgLabel(const OrgMap &org_map, const ID id, const CompressionLabel label)
    {
        auto it = org_map.find(id);
        if (it == org_map.end())
        {
            return false;
        }

        switch (label)
        {
        case CompressionLabel::Company:
            return it->second.type == Company;
        case CompressionLabel::University:
            return it->second.type == University;
        default:
            return false;
        }
    }

    inline bool matchesPlaceOrgPersonLabel(const PlaceOrgPersonCompressionInput &input, const ID id, const CompressionLabel label)
    {
        switch (label)
        {
        case CompressionLabel::Continent:
        case CompressionLabel::Country:
        case CompressionLabel::City:
            return input.place_map != nullptr && matchesPlaceLabel(*input.place_map, id, label);
        case CompressionLabel::Company:
        case CompressionLabel::University:
            return input.org_map != nullptr && matchesOrgLabel(*input.org_map, id, label);
        case CompressionLabel::Person:
            return input.person_map != nullptr && input.person_map->find(id) != input.person_map->end();
        default:
            return false;
        }
    }

    inline NormalizedCompressionInput makeNormalizedCompressionInput(const PlaceOrgPersonCompressionInput &input)
    {
        NormalizedCompressionInput normalized;

        normalized.collect_root_ids = [input](const CompressionRootSpec &root) -> IDVec
        {
            IDVec roots;
            if (root.mode == CompressionRootMode::ExplicitRootIds)
            {
                roots = root.explicit_root_ids;
                sortIdsByOrder(roots, root.order);
                return roots;
            }

            if (root.input != CompressionInput::PlaceVertex || input.place_map == nullptr)
            {
                return roots;
            }

            for (const auto &entry : *input.place_map)
            {
                if (!root.filter_by_place_type || entry.second.type == root.place_type)
                {
                    roots.emplace_back(entry.first);
                }
            }

            sortIdsByOrder(roots, root.order);
            return roots;
        };

        normalized.collect_child_ids = [input](const CompressionRelationSpec &relation, const ID parent_id) -> IDVec
        {
            IDVec children;

            switch (relation.input)
            {
            case CompressionInput::PlaceIsPartOf:
                if (input.place_is_part_of_map != nullptr)
                {
                    auto it = input.place_is_part_of_map->find(parent_id);
                    if (it != input.place_is_part_of_map->end())
                    {
                        children = it->second;
                    }
                }
                break;
            case CompressionInput::OrgIsLocatedIn:
                if (input.org_is_located_in_map != nullptr)
                {
                    auto it = input.org_is_located_in_map->find(parent_id);
                    if (it != input.org_is_located_in_map->end())
                    {
                        children = it->second;
                    }
                }
                break;
            case CompressionInput::PersonIsLocatedIn:
                if (input.person_is_located_in_map != nullptr)
                {
                    auto it = input.person_is_located_in_map->find(parent_id);
                    if (it != input.person_is_located_in_map->end())
                    {
                        children = it->second.PersonId;
                    }
                }
                break;
            case CompressionInput::PersonStudyAt:
                if (input.study_at_map != nullptr)
                {
                    auto it = input.study_at_map->find(parent_id);
                    if (it != input.study_at_map->end())
                    {
                        children = it->second.PersonId;
                    }
                }
                break;
            case CompressionInput::PersonWorkAt:
                if (input.work_at_map != nullptr)
                {
                    auto it = input.work_at_map->find(parent_id);
                    if (it != input.work_at_map->end())
                    {
                        children = it->second.PersonId;
                    }
                }
                break;
            default:
                break;
            }

            IDVec filtered;
            filtered.reserve(children.size());
            for (const auto child_id : children)
            {
                if (matchesPlaceOrgPersonLabel(input, child_id, relation.child))
                {
                    filtered.emplace_back(child_id);
                }
            }

            sortIdsByOrder(filtered, relation.child_order);
            return filtered;
        };

        normalized.contains_vertex = [input](const CompressionLabel label, const ID id) -> bool
        {
            return matchesPlaceOrgPersonLabel(input, id, label);
        };

        normalized.collect_all_vertex_ids = [input](const CompressionLabel label) -> IDVec
        {
            (void)input;
            (void)label;
            return {};
        };

        return normalized;
    }

    inline NormalizedCompressionInput makeNormalizedCompressionInput(const TagClassTagCompressionInput &input)
    {
        NormalizedCompressionInput normalized;

        normalized.collect_root_ids = [input](const CompressionRootSpec &root) -> IDVec
        {
            IDVec roots;
            if (root.mode == CompressionRootMode::ExplicitRootIds)
            {
                roots = root.explicit_root_ids;
                sortIdsByOrder(roots, root.order);
                return roots;
            }

            if (root.input != CompressionInput::TagClassVertex || input.tag_class_map == nullptr)
            {
                return roots;
            }

            for (const auto &entry : *input.tag_class_map)
            {
                roots.emplace_back(entry.first);
            }

            sortIdsByOrder(roots, root.order);
            return roots;
        };

        normalized.collect_child_ids = [input](const CompressionRelationSpec &relation, const ID parent_id) -> IDVec
        {
            IDVec children;
            if (relation.input == CompressionInput::TagHasType && input.has_type_map != nullptr)
            {
                auto it = input.has_type_map->find(parent_id);
                if (it != input.has_type_map->end())
                {
                    children = it->second;
                }
            }

            IDVec filtered;
            filtered.reserve(children.size());
            for (const auto child_id : children)
            {
                if (input.tag_map != nullptr && input.tag_map->find(child_id) != input.tag_map->end())
                {
                    filtered.emplace_back(child_id);
                }
            }

            sortIdsByOrder(filtered, relation.child_order);
            return filtered;
        };

        normalized.contains_vertex = [input](const CompressionLabel label, const ID id) -> bool
        {
            switch (label)
            {
            case CompressionLabel::TagClass:
                return input.tag_class_map != nullptr && input.tag_class_map->find(id) != input.tag_class_map->end();
            case CompressionLabel::Tag:
                return input.tag_map != nullptr && input.tag_map->find(id) != input.tag_map->end();
            default:
                return false;
            }
        };

        normalized.collect_all_vertex_ids = [input](const CompressionLabel label) -> IDVec
        {
            (void)input;
            (void)label;
            return {};
        };

        return normalized;
    }

    inline NormalizedCompressionInput makeNormalizedCompressionInput(const ForumPostCompressionInput &input)
    {
        NormalizedCompressionInput normalized;

        normalized.collect_root_ids = [input](const CompressionRootSpec &root) -> IDVec
        {
            IDVec roots;
            if (root.mode == CompressionRootMode::ExplicitRootIds)
            {
                roots = root.explicit_root_ids.empty() ? input.person_root_ids : root.explicit_root_ids;
                sortIdsByOrder(roots, root.order);
                return roots;
            }
            return roots;
        };

        normalized.collect_child_ids = [input](const CompressionRelationSpec &relation, const ID parent_id) -> IDVec
        {
            IDVec children;
            switch (relation.input)
            {
            case CompressionInput::ForumHasModerator:
                if (input.has_moderator_map != nullptr)
                {
                    auto it = input.has_moderator_map->find(parent_id);
                    if (it != input.has_moderator_map->end())
                    {
                        children = it->second.ForumId;
                    }
                }
                break;
            case CompressionInput::ForumContainerOf:
                if (input.container_of_map != nullptr)
                {
                    auto it = input.container_of_map->find(parent_id);
                    if (it != input.container_of_map->end())
                    {
                        children = it->second.PostId;
                    }
                }
                break;
            default:
                break;
            }

            IDVec filtered;
            filtered.reserve(children.size());
            for (const auto child_id : children)
            {
                switch (relation.child)
                {
                case CompressionLabel::Forum:
                    if (input.forum_map != nullptr && input.forum_map->find(child_id) != input.forum_map->end())
                    {
                        filtered.emplace_back(child_id);
                    }
                    break;
                case CompressionLabel::Post:
                    if (input.post_map != nullptr && input.post_map->find(child_id) != input.post_map->end())
                    {
                        filtered.emplace_back(child_id);
                    }
                    break;
                default:
                    break;
                }
            }
            sortIdsByOrder(filtered, relation.child_order);
            return filtered;
        };

        normalized.contains_vertex = [input](const CompressionLabel label, const ID id) -> bool
        {
            switch (label)
            {
            case CompressionLabel::Person:
                return std::find(input.person_root_ids.begin(), input.person_root_ids.end(), id) != input.person_root_ids.end();
            case CompressionLabel::Forum:
                return input.forum_map != nullptr && input.forum_map->find(id) != input.forum_map->end();
            case CompressionLabel::Post:
                return input.post_map != nullptr && input.post_map->find(id) != input.post_map->end();
            default:
                return false;
            }
        };

        normalized.collect_all_vertex_ids = [input](const CompressionLabel label) -> IDVec
        {
            IDVec ids;
            switch (label)
            {
            case CompressionLabel::Forum:
                if (input.forum_map != nullptr)
                {
                    for (const auto &entry : *input.forum_map)
                    {
                        ids.emplace_back(entry.first);
                    }
                }
                break;
            default:
                break;
            }
            return ids;
        };

        return normalized;
    }

} // namespace BI
