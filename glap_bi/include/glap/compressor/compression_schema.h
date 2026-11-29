#pragma once
#include "types.h"

namespace BI
{

    enum class CompressionLabel : uint8_t
    {
        Continent,
        Country,
        City,
        Company,
        University,
        Person,
        TagClass,
        Tag,
        Forum,
        Post,
        Comment
    };

    enum class CompressionInput : uint8_t
    {
        PlaceVertex,
        OrgVertex,
        PersonVertex,
        PlaceIsPartOf,
        OrgIsLocatedIn,
        PersonIsLocatedIn,
        PersonStudyAt,
        PersonWorkAt,
        TagClassVertex,
        TagVertex,
        TagHasType,
        ForumVertex,
        ForumHasModerator,
        ForumContainerOf,
        PostVertex,
        CommentVertex,
        CommentReplyOfPost,
        CommentReplyOfComment
    };

    enum class CompressionCardinality : uint8_t
    {
        OneToMany,
        ManyToOne,
        ManyToMany
    };

    enum class CompressionOrder : uint8_t
    {
        InputOrder,
        RawIdAscending
    };

    enum class CompressionRelationRole : uint8_t
    {
        Ordering,
        AccessOnly
    };

    enum class CompressionRootMode : uint8_t
    {
        RootLabel,
        ExplicitRootIds
    };

    enum class CompressionIndexKind : uint8_t
    {
        None,
        RangeIndex,
        EdgePack
    };

    struct CompressionVertexSpec
    {
        CompressionLabel label;
        const char *name;
        CompressionInput input;
        bool owns_dense_vid_space = true;
    };

    struct CompressionRootSpec
    {
        CompressionRootMode mode = CompressionRootMode::RootLabel;
        CompressionLabel label;
        CompressionInput input;
        CompressionOrder order = CompressionOrder::RawIdAscending;
        IDVec explicit_root_ids;
        bool filter_by_place_type = false;
        PlaceType place_type = Continent;

        static CompressionRootSpec fromRootLabel(
            const CompressionLabel label,
            const CompressionInput input,
            const CompressionOrder order = CompressionOrder::RawIdAscending,
            const bool filter_by_place_type = false,
            const PlaceType place_type = Continent)
        {
            CompressionRootSpec root;
            root.mode = CompressionRootMode::RootLabel;
            root.label = label;
            root.input = input;
            root.order = order;
            root.filter_by_place_type = filter_by_place_type;
            root.place_type = place_type;
            return root;
        }

        static CompressionRootSpec fromExplicitRootIds(
            const CompressionLabel label,
            const CompressionInput input,
            IDVec root_ids,
            const CompressionOrder order = CompressionOrder::InputOrder)
        {
            CompressionRootSpec root;
            root.mode = CompressionRootMode::ExplicitRootIds;
            root.label = label;
            root.input = input;
            root.order = order;
            root.explicit_root_ids = std::move(root_ids);
            return root;
        }
    };

    struct CompressionRelationSpec
    {
        const char *name;
        CompressionInput input;
        CompressionLabel parent;
        CompressionLabel child;
        CompressionCardinality cardinality;
        CompressionRelationRole role = CompressionRelationRole::Ordering;
        CompressionOrder child_order = CompressionOrder::RawIdAscending;
        CompressionIndexKind index_kind = CompressionIndexKind::RangeIndex;
        const char *graph_index = nullptr;
        const char *graph_fallback_index = nullptr;
        bool supports_range_propagation = false;

        bool drivesChildOrder() const
        {
            return role == CompressionRelationRole::Ordering;
        }
    };

    struct CompressionSchema
    {
        const char *name;
        CompressionRootSpec root;
        std::vector<CompressionVertexSpec> vertices;
        std::vector<CompressionRelationSpec> relations;
        std::vector<CompressionLabel> label_order;

        const CompressionVertexSpec *findVertexSpec(const CompressionLabel label) const
        {
            for (const auto &vertex : vertices)
            {
                if (vertex.label == label)
                {
                    return &vertex;
                }
            }
            return nullptr;
        }

        std::vector<const CompressionRelationSpec *> outgoingRelations(const CompressionLabel parent) const
        {
            std::vector<const CompressionRelationSpec *> outgoing;
            for (const auto &relation : relations)
            {
                if (relation.parent == parent)
                {
                    outgoing.emplace_back(&relation);
                }
            }
            return outgoing;
        }

        const CompressionRelationSpec *findOrderingParent(const CompressionLabel child) const
        {
            for (const auto &relation : relations)
            {
                if (relation.child == child && relation.drivesChildOrder())
                {
                    return &relation;
                }
            }
            return nullptr;
        }
    };

    inline const char *toString(const CompressionLabel label)
    {
        switch (label)
        {
        case CompressionLabel::Continent:
            return "Continent";
        case CompressionLabel::Country:
            return "Country";
        case CompressionLabel::City:
            return "City";
        case CompressionLabel::Company:
            return "Company";
        case CompressionLabel::University:
            return "University";
        case CompressionLabel::Person:
            return "Person";
        case CompressionLabel::TagClass:
            return "TagClass";
        case CompressionLabel::Tag:
            return "Tag";
        case CompressionLabel::Forum:
            return "Forum";
        case CompressionLabel::Post:
            return "Post";
        case CompressionLabel::Comment:
            return "Comment";
        }
        return "Unknown";
    }

    inline CompressionSchema makePlaceOrgPersonCompressionSchema()
    {
        CompressionSchema schema;
        schema.name = "PlaceOrgPerson";
        schema.root = CompressionRootSpec::fromRootLabel(
            CompressionLabel::Continent,
            CompressionInput::PlaceVertex,
            CompressionOrder::RawIdAscending,
            true,
            Continent);

        schema.vertices = {
            {CompressionLabel::Continent, "Continent", CompressionInput::PlaceVertex},
            {CompressionLabel::Country, "Country", CompressionInput::PlaceVertex},
            {CompressionLabel::City, "City", CompressionInput::PlaceVertex},
            {CompressionLabel::Company, "Company", CompressionInput::OrgVertex},
            {CompressionLabel::University, "University", CompressionInput::OrgVertex},
            {CompressionLabel::Person, "Person", CompressionInput::PersonVertex}};

        schema.relations = {
            {"ContinentCountry",
             CompressionInput::PlaceIsPartOf,
             CompressionLabel::Continent,
             CompressionLabel::Country,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "contCountry",
             nullptr,
             true},
            {"CountryCity",
             CompressionInput::PlaceIsPartOf,
             CompressionLabel::Country,
             CompressionLabel::City,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "cntyCity",
             "cntyCityNaive",
             true},
            {"CountryCompany",
             CompressionInput::OrgIsLocatedIn,
             CompressionLabel::Country,
             CompressionLabel::Company,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "cntyCompany",
             nullptr,
             false},
            {"CityUniversity",
             CompressionInput::OrgIsLocatedIn,
             CompressionLabel::City,
             CompressionLabel::University,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "cityUniv",
             nullptr,
             false},
            {"CityPerson",
             CompressionInput::PersonIsLocatedIn,
             CompressionLabel::City,
             CompressionLabel::Person,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "cityPerson",
             "cityPersonNaive",
             true},
            {"UniversityPerson",
             CompressionInput::PersonStudyAt,
             CompressionLabel::University,
             CompressionLabel::Person,
             CompressionCardinality::ManyToMany,
             CompressionRelationRole::AccessOnly,
             CompressionOrder::InputOrder,
             CompressionIndexKind::EdgePack,
             "univStudents",
             nullptr,
             false},
            {"CompanyPerson",
             CompressionInput::PersonWorkAt,
             CompressionLabel::Company,
             CompressionLabel::Person,
             CompressionCardinality::ManyToMany,
             CompressionRelationRole::AccessOnly,
             CompressionOrder::InputOrder,
             CompressionIndexKind::EdgePack,
             "compWorkers",
             nullptr,
             false}};

        schema.label_order = {
            CompressionLabel::Continent,
            CompressionLabel::Country,
            CompressionLabel::City,
            CompressionLabel::Company,
            CompressionLabel::University,
            CompressionLabel::Person};

        return schema;
    }

    inline CompressionSchema makeTagClassTagCompressionSchema()
    {
        CompressionSchema schema;
        schema.name = "TagClassTag";
        schema.root = CompressionRootSpec::fromRootLabel(
            CompressionLabel::TagClass,
            CompressionInput::TagClassVertex,
            CompressionOrder::RawIdAscending);

        schema.vertices = {
            {CompressionLabel::TagClass, "TagClass", CompressionInput::TagClassVertex},
            {CompressionLabel::Tag, "Tag", CompressionInput::TagVertex}};

        schema.relations = {
            {"TagClassTag",
             CompressionInput::TagHasType,
             CompressionLabel::TagClass,
             CompressionLabel::Tag,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "tagClassTag",
             "tagClassTagNaive",
             false}};

        schema.label_order = {
            CompressionLabel::TagClass,
            CompressionLabel::Tag};

        return schema;
    }

    inline CompressionSchema makePersonForumPostCompressionSchema(IDVec person_root_ids)
    {
        CompressionSchema schema;
        schema.name = "PersonForumPost";
        schema.root = CompressionRootSpec::fromExplicitRootIds(
            CompressionLabel::Person,
            CompressionInput::PersonVertex,
            std::move(person_root_ids),
            CompressionOrder::InputOrder);

        schema.vertices = {
            {CompressionLabel::Person, "Person", CompressionInput::PersonVertex, false},
            {CompressionLabel::Forum, "Forum", CompressionInput::ForumVertex},
            {CompressionLabel::Post, "Post", CompressionInput::PostVertex}};

        schema.relations = {
            {"PersonForum",
             CompressionInput::ForumHasModerator,
             CompressionLabel::Person,
             CompressionLabel::Forum,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "perModForum",
             "perModForumNaive",
             false},
            {"ForumPost",
             CompressionInput::ForumContainerOf,
             CompressionLabel::Forum,
             CompressionLabel::Post,
             CompressionCardinality::OneToMany,
             CompressionRelationRole::Ordering,
             CompressionOrder::InputOrder,
             CompressionIndexKind::RangeIndex,
             "forumPost",
             "forumPostNaive",
             false}};

        schema.label_order = {
            CompressionLabel::Person,
            CompressionLabel::Forum,
            CompressionLabel::Post};
        return schema;
    }

} // namespace BI
