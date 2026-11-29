#pragma once
#include "../../graph/types.h"
#include "../cuda_base.cuh"

/* Graph */
namespace BI
{

    /* -------------- Graph -------------- */
    /* static */

    // vertex attribute of static part: name, url
    typedef struct VertexAttr
    {
        LongString name;
        LongString url;
    } VertexAttr;

    // vertex of static part: id, name, url
    typedef struct Vertex
    {
        IDVec id;
        StrPack name;
        StrPack url;

        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & id;
            ar & name;
            ar & url;
        }
    } Vertex;

    // [N] static/Place/part-*.csv: id | name | url | type
    typedef struct PlaceAttr
    {
        LongString name;
        LongString url;
        PlaceType type;
    } PlaceAttr;
    // id -> name, url, type
    using PlaceMap = std::unordered_map<ID, PlaceAttr>;

    using Place = Vertex;

    // [E] static/Place_isPartOf_Place/part-*.csv: Place1Id | Place2Id
    // id -> ids
    using isPartOfMap = std::unordered_map<ID, IDVec>;

    // [N] static/Organisation/part-*.csv: id | type | name | url
    typedef struct OrgAttr : public VertexAttr
    {
        OrgType type;
        // constructor
        OrgAttr() {}
        OrgAttr(OrgType type, LongString name, LongString url)
        {
            this->type = type;
            this->name = name;
            this->url = url;
        }
    } OrgAttr;
    // id -> type, name, url
    using OrgMap = std::unordered_map<ID, OrgAttr>;

    // [E] static/Organisation_isLocatedIn_Place/part-*.csv: OrganisationId | PlaceId
    // PlaceId -> OrganisationId(s)
    using orgLocatedInMap = std::unordered_map<ID, IDVec>;

    // [N] static/TagClass/part-*.csv: id | name | url
    using TagClassAttr = VertexAttr;
    // id -> name, url
    using TagClassMap = std::map<ID, TagClassAttr>;

    using TagClass = Vertex;

    // [E] static/TagClass_isSubclassOf_TagClass/part-*.csv: TagClass1Id | TagClass2Id
    // TagClass2Id -> TagClass1Id(s)
    using isSubclassOfMap = std::unordered_map<ID, IDVec>;

    // TagClass VID -> subTagClass in VIDVec
    using subClassMap = std::unordered_map<VID, VIDVec>;

    // [N] static/Tag/part-*.csv: id | name | url
    using TagAttr = VertexAttr;
    // id -> name, url
    using TagMap = std::unordered_map<ID, TagAttr>;

    using Tag = Vertex;

    // [E] static/Tag_hasType_TagClass/part-*.csv: TagId | TagClassId
    // TagClassId -> TagId(s)
    using hasTypeMap = std::unordered_map<ID, IDVec>;

    /* dynamic */
    // [N] dynamic/Person/part-*.csv: creationDate | id | firstName | lastName | gender | birthday | locationIP | browserUsed | language | email
    typedef struct PersonAttr
    {
        DateTime creationDate;
        String firstName;
        String lastName;
        String gender;
        Date birthday;
        String locationIP;
        String browserUsed;
        String language;  // {String}
        LongString email; // {LongString}
    } PersonAttr;
    // id -> PersonAttr
    using PersonMap = std::unordered_map<ID, PersonAttr>;

    typedef struct Language
    {
        StrPack name;
        void addLanguage(const std::string &name)
        {
            this->name.addStr(name);
        }
        // get size(true number of languages)
        uint32_t size() const
        {
            return name.offset.size() - 1;
        }

        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & name;
        }
    } Language;

    typedef struct Person
    {
        DateTimeVec creationDate;
        IDVec id;
        StrPack firstName;
        StrPack lastName;
        StrPack gender;
        DateVec birthday;
        StrPack email; // {LongString}
        // StrPack speaks; // {String}
        EdgePack speaks; // {off, value(VID)}
        StrPack browserUsed;
        StrPack locationIP;

        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & creationDate;
            ar & id;
            ar & firstName;
            ar & lastName;
            ar & gender;
            ar & birthday;
            ar & email;
            ar & speaks;
            ar & browserUsed;
            ar & locationIP;
        }

    } Person;

    // [E] dynamic/Person_isLocatedIn_City/part-*.csv: creationDate | PersonId | CityId
    typedef struct isLocatedInAttr
    {
        // DateTimeVec creationDate;
        IDVec PersonId;
    } isLocatedInAttr;
    // CityId -> personId
    using isLocatedInMap = std::unordered_map<ID, isLocatedInAttr>;

    // [E] dynamic/Person_knows_Person/part-*.csv: creationDate | Person1Id | Person2Id
    typedef struct knowsAttr
    {
        DateTimeVec creationDate;
        IDVec PersonId;
    } knowsAttr;
    // Person1Id -> personId, creationDate
    // Note: the edge is stored twice
    using knowsMap = std::unordered_map<ID, knowsAttr>;

    // [E] dynamic/Person_likes_Post/part-*.csv creationDate | PersonId | PostId
    // [E] dynamic/Person_likes_Comment/part-*.csv creationDate | PersonId | CommentId
    typedef struct likesAttr
    {
        DateTimeVec creationDate;
        IDVec MsgId;
    } likesAttr;
    // personId -> MsgId(s), creationDate
    using likesMap = std::unordered_map<ID, likesAttr>;
    typedef struct likersAttr
    {
        DateTimeVec creationDate;
        IDVec PersonId;
    } likersAttr;
    // msgId -> personId(s), creationDate
    using likersMap = std::unordered_map<ID, likersAttr>;

    // [E] dynamic/Person_hasInterest_Tag/part-*.csv: creationDate | personId | interestId
    typedef struct hasInterestAttr
    {
        // DateTimeVec creationDate;
        IDVec PersonId;
    } hasInterestAttr;
    // TagId -> personId
    using hasInterestMap = std::unordered_map<ID, hasInterestAttr>;

    // [E] dynamic/Person_studyAt_University/part-*.csv: creationDate | PersonId | UniversityId | classYear
    typedef struct univStuAttr
    {
        // DateTimeVec creationDate;
        IDVec PersonId;
        std::vector<uint32_t> classYear;
    } univStuAttr;
    // UniversityId -> personId, classYear
    using univStuMap = std::unordered_map<ID, univStuAttr>;

    // [E] dynamic/Person_workAt_Company/part-*.csv: creationDate | PersonId | CompanyId | workFrom
    typedef struct compWorkerAttr
    {
        // DateTimeVec creationDate;
        IDVec PersonId;
        std::vector<uint32_t> workFrom;
    } compWorkerAttr;
    // CompanyId -> personId, workFrom
    using compWorkerMap = std::unordered_map<ID, compWorkerAttr>;

    // [N] dynamic/Forum/part-*.csv: creationDate | id | title
    typedef struct ForumAttr
    {
        DateTime creationDate;
        LongString title;
    } ForumAttr;
    // id -> ForumAttr
    using ForumMap = std::map<ID, ForumAttr>;

    typedef struct Forum
    {
        DateTimeVec creationDate;
        IDVec id;
        StrPack title;

        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & creationDate;
            ar & id;
            ar & title;
        }
    } Forum;

    // [E] dynamic/Forum_hasModerator_Person/part-*.csv: creationDate | ForumId | PersonId
    typedef struct hasModeratorAttr
    {
        DateTimeVec creationDate;
        IDVec ForumId;
    } hasModeratorAttr;
    // PersonId -> forumId, creationDate
    using hasModeratorMap = std::unordered_map<ID, hasModeratorAttr>;

    // [E] dynamic/Forum_hasMember_Person/part-*.csv: creationDate | ForumId | PersonId
    typedef struct hasMemberAttr
    {
        DateTimeVec creationDate;
        IDVec PersonId;
    } hasMemberAttr;
    // ForumId -> PersonId, creationDate
    using hasMemberMap = std::unordered_map<ID, hasMemberAttr>;

    // [E] dynamic/Forum_containerOf_Post/part-*.csv: creationDate | ForumId | PostId
    typedef struct containerOfAttr
    {
        DateTimeVec creationDate;
        IDVec PostId;
    } containerOfAttr;
    // ForumId -> postId, creationDate
    using containerOfMap = std::unordered_map<ID, containerOfAttr>;

    // [E] dynamic/Forum_hasTag_Tag/part-*.csv: creationDate | ForumId | TagId
    typedef struct taggedForumAttr
    {
        IDVec ForumId;
    } taggedForumAttr;
    // TagId -> ForumId(s)
    using taggedForumMap = std::unordered_map<ID, taggedForumAttr>;

    /* Message */
    typedef struct MsgAttr
    {
        DateTime creationDate;
        String locationIP;
        String browserUsed;
        Text content;
        uint32_t length;
    } MsgAttr;

    typedef struct Msg
    {
        DateTimeVec creationDate;
        IDVec id;
        StrPack locationIP;
        StrPack browserUsed;
        TextPack content;
        std::vector<uint32_t> length;
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & creationDate;
            ar & id;
            ar & locationIP;
            ar & browserUsed;
            ar & content;
            ar & length;
        }
    } Msg;

    // Msg_hasCreator_Person: creationDate | PostId | PersonId
    typedef struct hasCreatorAttr
    {
        // DateTimeVec creationDate;
        IDVec MsgId;
    } hasCreatorAttr;
    // PersonId -> MsgId(s)
    using createMap = std::unordered_map<ID, hasCreatorAttr>;
    // MsgVid -> PersonVid(s)
    using creatorMap = std::unordered_map<VID, VIDVec>;

    // Msg_hasTag_Tag: creationDate | PostId | TagId
    typedef struct hasTagAttr
    {
        // DateTimeVec creationDate;
        IDVec TagId;
    } hasTagAttr;
    // MsgId -> tagId(s)
    using msgHasTagMap = std::unordered_map<ID, hasTagAttr>;

    typedef struct taggedMsgAttr
    {
        IDVec MsgId;
    } taggedMsgAttr;
    // TagId -> MsgId(s)
    using taggedMsgMap = std::unordered_map<ID, taggedMsgAttr>;

    // Msg_isLocatedIn_Country: creationDate | MsgId | CountryId
    typedef struct msgInCountryAttr
    {
        IDVec MsgId;
    } msgInCountryAttr;
    // CountryId -> MsgId(s)
    using msgInCountryMap = std::unordered_map<ID, msgInCountryAttr>;

    // [N] dynamic/Post/part-*.csv: creationDate | id | imageFile | locationIP | browserUsed | language | content | length
    typedef struct PostAttr : public MsgAttr
    {
        String imageFile;
        String language;
        // Default constructor
        PostAttr() = default;
        // Constructor that accepts all fields
        PostAttr(DateTime creationDate, String imageFile, String locationIP, String browserUsed, String language, String content, uint32_t length)
            : MsgAttr({creationDate, locationIP, browserUsed, content, length}), // Base class initialization
              imageFile(imageFile),
              language(language)
        {
        }
    } PostAttr;
    // id -> PostAttr
    using PostMap = std::unordered_map<ID, PostAttr>;

    typedef struct Post : public Msg
    {
        StrPack imageFile;
        // StrPack language;
        VIDVec language;
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar &boost::serialization::base_object<Msg>(*this);
            ar & imageFile;
            ar & language;
        }
    } Post;

    // [E] dynamic/Post_hasCreator_Person/part-*.csv: creationDate | PostId | PersonId
    // Msg_hasCreator_Person: creationDate | PostId | PersonId

    // [E] dynamic/Post_hasTag_Tag/part-*.csv: creationDate | PostId | TagId
    // Msg_hasTag_Tag: creationDate | PostId | TagId

    // [E] dynamic/Post_isLocatedIn_Country.csv: creationDate | PostId | CountryId
    // Msg_isLocatedIn_Country: creationDate | MsgId | CountryId

    // [N] dynamic/Comment/part-*.csv: creationDate | id | locationIP | browserUsed | content | length
    typedef struct CommentAttr : public MsgAttr
    {
        // Default constructor
        CommentAttr() = default;
        // Constructor that accepts all fields
        CommentAttr(DateTime creationDate, String locationIP, String browserUsed, String content, uint32_t length)
            : MsgAttr({creationDate, locationIP, browserUsed, content, length}) // Base class initialization
        {
        }
    } CommentAttr;
    // id -> CommentAttr
    using CommentMap = std::unordered_map<ID, CommentAttr>;

    typedef struct Comment : public Msg
    {
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar &boost::serialization::base_object<Msg>(*this);
        }
    } Comment;

    // [E] dynamic/Comment_replyOf_Post/part-*.csv: creationDate | CommentId | PostId
    // [E] dynamic/Comment_replyOf_Comment/part-*.csv: creationDate | Comment1Id | Comment2Id
    typedef struct replyOfAttr
    {
        DateTimeVec creationDate;
        IDVec CommentId;
    } replyOfAttr;
    // PostId -> commentId, creationDate
    using replyOfPostMap = std::unordered_map<ID, replyOfAttr>;
    // comment2Id -> comment1Id, creationDate
    using replyOfCommentMap = std::unordered_map<ID, replyOfAttr>;

    // [E] dynamic/Comment_hasCreator_Person/part-*.csv: creationDate | CommentId | PersonId
    // Msg_hasCreator_Person: creationDate | PostId | PersonId

    // [E] dynamic/Comment_hasTag_Tag/part-*.csv: creationDate | CommentId | TagId
    // Msg_hasTag_Tag: creationDate | PostId | TagId

    // [E] dynamic/Comment_isLocatedIn_Country/part-*.csv: creationDate | CommentId | CountryId
    // Msg_isLocatedIn_Country: creationDate | MsgId | CountryId

} // namespace BI
