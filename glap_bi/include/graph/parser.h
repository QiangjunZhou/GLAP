#include <dirent.h>

#include <algorithm>
#include <fstream>

#include <boost/iostreams/filter/gzip.hpp>
#include <boost/iostreams/filtering_stream.hpp>

#include "types.h"
#include "../glap/compressor/ingestion_metrics.h"
#include "../glap/compressor/loader.h"

/* Parser */
namespace BI
{

    // Open a directory and get all files
    std::vector<std::string> getFilesInDirectory(const std::string &directoryPath)
    {
        ScopedGraphLoadPhase timer(GraphLoadPhase::CsvParse);
        std::vector<std::string> files;
        struct dirent *entry;
        DIR *dir = opendir(directoryPath.c_str());

        if (dir == NULL)
        {
            std::cerr << "Error opening directory." << std::endl;
            return files;
        }
        while ((entry = readdir(dir)) != NULL)
        {
            std::string fileName = entry->d_name;
            const bool is_csv = fileName.size() >= 4 && fileName.compare(fileName.size() - 4, 4, ".csv") == 0;
            const bool is_gzip_csv = fileName.size() >= 7 && fileName.compare(fileName.size() - 7, 7, ".csv.gz") == 0;
            if (is_csv || is_gzip_csv)
            {
                files.push_back(directoryPath + "/" + fileName);
            }
        }
        closedir(dir);
        std::sort(files.begin(), files.end());
        return files;
    }

    // Define a variadic template for the parse function
    template <typename Map, typename... Args>
    bool CSVList2Map(const std::vector<std::string> &filepaths,
                     Map &map,
                     bool (*parseFunc)(const std::string &, Map &, Args &...),
                     Args &...args);
    // Define a function to read a CSV file and process each line using a provided function
    bool readCSVFile(const std::string &filename,
                     std::function<bool(const std::vector<std::string> &)> processLine,
                     size_t expectedFields);

    // [N] static/Place/part-*.csv: id | name | url | type
    bool parsePlaceCSV2Map(const std::string &filename, PlaceMap &map, IDVec &continent_id);
    // [E] static/Place_isPartOf_Place/part-*.csv: Place1Id | Place2Id
    bool parsePlaceIsPartOfCSV2Map(const std::string &filename, isPartOfMap &map);

    // [N] static/Organisation/part-*.csv: id | type | name | url
    bool parseOrgCSV2Map(const std::string &filename, OrgMap &map);
    // [E] static/Organisation_isLocatedIn_Place/part-*.csv: OrganisationId | PlaceId
    bool parseOrgIsLocatedInCSV2Map(const std::string &filename, orgLocatedInMap &map);

    // [N] static/TagClass/part-*.csv: id | name | url
    bool parseTagClassCSV2Map(const std::string &filename, TagClassMap &map);
    // [E] static/TagClass_isSubclassOf_TagClass/part-*.csv: TagClass1Id | TagClass2Id
    bool parseTagClassIsSubclassOfCSV2Map(const std::string &filename, isSubclassOfMap &map);

    bool loadTagClass(const std::string &path, Graph &graph)
    {
        // [N] static/TagClass/part-*.csv: id | name | url
        std::string tagClass_dir = path + "static/TagClass";
        std::vector<std::string> tagClass_files = getFilesInDirectory(tagClass_dir);
        TagClassMap tagClass_map;
        if (!CSVList2Map(tagClass_files, tagClass_map, parseTagClassCSV2Map))
        {
            printf("Error: failed to parse tagClass\n");
            return false;
        }
        // [E] static/TagClass_isSubclassOf_TagClass/part-*.csv: TagClass1Id | TagClass2Id
        std::string isSubclassOf_dir = path + "static/TagClass_isSubclassOf_TagClass";
        std::vector<std::string> isSubclassOf_files = getFilesInDirectory(isSubclassOf_dir);
        isSubclassOfMap isSubclassOf_map;
        if (!CSVList2Map(isSubclassOf_files, isSubclassOf_map, parseTagClassIsSubclassOfCSV2Map))
        {
            printf("Error: failed to parse isSubclassOf\n");
            return false;
        }
        // Add TagClass and isSubclassOf edges to graph
        graph.loadTagClass(tagClass_map, isSubclassOf_map);
        return true;
    }

    // [N] static/Tag/part-*.csv: id | name | url
    bool parseTagCSV2Map(const std::string &filename, TagMap &map);
    // [E] static/Tag_hasType_TagClass/part-*.csv: TagId | TagClassId
    bool parseTagHasTypeCSV2Map(const std::string &filename, hasTypeMap &map);

    bool loadTag(const std::string &path, Graph &graph)
    {
        // [N] static/Tag/part-*.csv: id | name | url
        std::string tag_dir = path + "static/Tag";
        std::vector<std::string> tag_files = getFilesInDirectory(tag_dir);
        TagMap tag_map;
        if (!CSVList2Map(tag_files, tag_map, parseTagCSV2Map))
        {
            printf("Error: failed to parse tag\n");
            return false;
        }
        // [E] static/Tag_hasType_TagClass/part-*.csv: TagId | TagClassId
        std::string hasType_dir = path + "static/Tag_hasType_TagClass";
        std::vector<std::string> hasType_files = getFilesInDirectory(hasType_dir);
        hasTypeMap hasType_map;
        if (!CSVList2Map(hasType_files, hasType_map, parseTagHasTypeCSV2Map))
        {
            printf("Error: failed to parse hasType\n");
            return false;
        }

        buildRangeGraphForLoadMode(
            [&]()
            {
                CompressionSchema schema = makeTagClassTagCompressionSchema();
                TagClassMap tagClass_root_map;
                for (const auto &id : graph.tagClass.id)
                {
                    tagClass_root_map[id] = {};
                }
                TagClassTagCompressionInput input = {
                    &tagClass_root_map,
                    &tag_map,
                    &hasType_map};

                CompressionPlan plan = RangeCompressor::plan(schema, input);
                graph.applyTagCompressionPlan(plan, tag_map);
            },
            [&]()
            {
                graph.loadTag(tag_map, hasType_map);
            });

        return true;
    }

    // [N] dynamic/Person/part-*.csv: creationDate | id | firstName | lastName | gender | birthday | locationIP | browserUsed | language | email
    bool parsePersonCSV2Map(const std::string &filename, PersonMap &map);
    // [E] dynamic/Person_isLocatedIn_City/part-*.csv: creationDate | PersonId | CityId
    bool parsePersonIsLocatedInCSV2Map(const std::string &filename, isLocatedInMap &map);

    bool loadPlaceOrgPerson(const std::string &path, Graph &graph)
    {
        IDVec continent_id;

        // [N] static/Place/part-*.csv: id | name | url | type
        std::string place_dir = path + "static/Place";
        std::vector<std::string> place_files = getFilesInDirectory(place_dir);
        PlaceMap place_map;
        if (!CSVList2Map(place_files, place_map, parsePlaceCSV2Map, continent_id))
        {
            printf("Error: failed to parse place\n");
            return false;
        }

        // [E] static/Place_isPartOf_Place/part-*.csv: Place1Id | Place2Id
        std::string isPartOf_dir = path + "static/Place_isPartOf_Place";
        std::vector<std::string> isPartOf_files = getFilesInDirectory(isPartOf_dir);
        isPartOfMap isPartOf_map;
        if (!CSVList2Map(isPartOf_files, isPartOf_map, parsePlaceIsPartOfCSV2Map))
        {
            printf("Error: failed to parse isPartOf\n");
            return false;
        }

        // [N] static/Organisation/part-*.csv: id | type | name | url
        std::string org_dir = path + "static/Organisation";
        std::vector<std::string> org_files = getFilesInDirectory(org_dir);
        OrgMap org_map;
        if (!CSVList2Map(org_files, org_map, parseOrgCSV2Map))
        {
            printf("Error: failed to parse org\n");
            return false;
        }

        // [E] static/Organisation_isLocatedIn_Place/part-*.csv: OrganisationId | PlaceId
        std::string orgLocatedIn_dir = path + "static/Organisation_isLocatedIn_Place";
        std::vector<std::string> orgLocatedIn_files = getFilesInDirectory(orgLocatedIn_dir);
        orgLocatedInMap orgLocatedIn_map;
        if (!CSVList2Map(orgLocatedIn_files, orgLocatedIn_map, parseOrgIsLocatedInCSV2Map))
        {
            printf("Error: failed to parse org isLocatedIn\n");
            return false;
        }

        // [N] dynamic/Person/part-*.csv: creationDate | id | firstName | lastName | gender | birthday | locationIP | browserUsed | language | email
        std::string person_dir = path + "dynamic/Person";
        std::vector<std::string> person_files = getFilesInDirectory(person_dir);
        PersonMap person_map;
        if (!CSVList2Map(person_files, person_map, parsePersonCSV2Map))
        {
            printf("Error: failed to parse person\n");
            return false;
        }

        // [E] dynamic/Person_isLocatedIn_City/part-*.csv: creationDate | PersonId | CityId
        std::string personLocatedIn_dir = path + "dynamic/Person_isLocatedIn_City";
        std::vector<std::string> personLocatedIn_files = getFilesInDirectory(personLocatedIn_dir);
        isLocatedInMap personLocatedIn_map;
        if (!CSVList2Map(personLocatedIn_files, personLocatedIn_map, parsePersonIsLocatedInCSV2Map))
        {
            printf("Error: failed to parse person isLocatedIn\n");
            return false;
        }

        buildRangeGraphForLoadMode(
            [&]()
            {
                CompressionSchema schema = makePlaceOrgPersonCompressionSchema();
                PlaceOrgPersonCompressionInput input = {
                    &place_map,
                    &isPartOf_map,
                    &org_map,
                    &orgLocatedIn_map,
                    &person_map,
                    &personLocatedIn_map,
                    nullptr,
                    nullptr};
                CompressionPlan plan = RangeCompressor::plan(schema, input);
                graph.applyCompressionPlan(plan, place_map, org_map, person_map);
            },
            [&]()
            {
                graph.loadPlace(place_map, isPartOf_map, continent_id);
                graph.loadOrg(org_map, orgLocatedIn_map);
                graph.loadPerson(person_map, personLocatedIn_map);
            });

        return true;
    }

    // [E] dynamic/Person_knows_Person/part-*.csv: creationDate | Person1Id | Person2Id
    bool parsePersonKnowsCSV2Map(const std::string &filename, knowsMap &map);

    bool loadKnows(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Person_knows_Person/part-*.csv: creationDate | Person1Id | Person2Id
        std::string knows_dir = path + "dynamic/Person_knows_Person";
        std::vector<std::string> knows_files = getFilesInDirectory(knows_dir);
        knowsMap knows_map;
        if (!CSVList2Map(knows_files, knows_map, parsePersonKnowsCSV2Map))
        {
            printf("Error: failed to parse knows\n");
            return false;
        }
        // Add knows edges to graph
        graph.loadKnows(knows_map);
        return true;
    }

    // [E] dynamic/Person_hasInterest_Tag/part-*.csv: creationDate | personId | interestId
    bool parsePersonHasInterestCSV2Map(const std::string &filename, hasInterestMap &map);

    bool loadHasInterest(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Person_hasInterest_Tag/part-*.csv: creationDate | personId | interestId
        std::string hasInterest_dir = path + "dynamic/Person_hasInterest_Tag";
        std::vector<std::string> hasInterest_files = getFilesInDirectory(hasInterest_dir);
        hasInterestMap hasInterest_map;
        if (!CSVList2Map(hasInterest_files, hasInterest_map, parsePersonHasInterestCSV2Map))
        {
            printf("Error: failed to parse hasInterest\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                InterestCompressionPlan plan = RangeCompressor::planHasInterest(
                    graph.tag.id,
                    graph.personID2VID,
                    hasInterest_map);
                graph.applyHasInterestCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadHasInterest(hasInterest_map);
            });

        return true;
    }

    // [E] dynamic/Person_studyAt_University/part-*.csv: creationDate | PersonId | UniversityId | classYear
    bool parsePersonStudyAtCSV2Map(const std::string &filename, univStuMap &map);

    bool loadStudyAt(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Person_studyAt_University/part-*.csv: creationDate | PersonId | UniversityId | classYear
        std::string studyAt_dir = path + "dynamic/Person_studyAt_University";
        std::vector<std::string> studyAt_files = getFilesInDirectory(studyAt_dir);
        univStuMap studyAt_map;
        if (!CSVList2Map(studyAt_files, studyAt_map, parsePersonStudyAtCSV2Map))
        {
            printf("Error: failed to parse studyAt\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                StudyAtCompressionPlan plan = RangeCompressor::planStudyAt(
                    graph.university.id,
                    graph.personID2VID,
                    studyAt_map);
                graph.applyStudyAtCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadStudyAt(studyAt_map);
            });

        return true;
    }

    // [E] dynamic/Person_workAt_Company/part-*.csv: creationDate | PersonId | CompanyId | workFrom
    bool parsePersonWorkAtCSV2Map(const std::string &filename, compWorkerMap &map);

    bool loadWorkAt(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Person_workAt_Company/part-*.csv: creationDate | PersonId | CompanyId | workFrom
        std::string workAt_dir = path + "dynamic/Person_workAt_Company";
        std::vector<std::string> workAt_files = getFilesInDirectory(workAt_dir);
        compWorkerMap workAt_map;
        if (!CSVList2Map(workAt_files, workAt_map, parsePersonWorkAtCSV2Map))
        {
            printf("Error: failed to parse workAt\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                WorkAtCompressionPlan plan = RangeCompressor::planWorkAt(
                    graph.company.id,
                    graph.personID2VID,
                    workAt_map);
                graph.applyWorkAtCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadWorkAt(workAt_map);
            });

        return true;
    }

    // [N] dynamic/Forum/part-*.csv: creationDate | id | title
    bool parseForumCSV2Map(const std::string &filename, ForumMap &map);
    // [E] dynamic/Forum_hasModerator_Person/part-*.csv: creationDate | ForumId | PersonId
    bool parseForumHasModeratorCSV2Map(const std::string &filename, hasModeratorMap &map);
    // [E] dynamic/Forum_containerOf_Post/part-*.csv: creationDate | ForumId | PostId
    bool parseForumContainerOfCSV2Map(const std::string &filename, containerOfMap &map);
    // [N] dynamic/Post/part-*.csv: creationDate | id | imageFile | locationIP | browserUsed | language | content | length
    bool parsePostCSV2Map(const std::string &filename, PostMap &map);

    bool loadForumPost(const std::string &path, Graph &graph)
    {
        // [N] dynamic/Forum/part-*.csv: creationDate | id | title
        std::string forum_dir = path + "dynamic/Forum";
        std::vector<std::string> forum_files = getFilesInDirectory(forum_dir);
        ForumMap forum_map;
        if (!CSVList2Map(forum_files, forum_map, parseForumCSV2Map))
        {
            printf("Error: failed to parse forum\n");
            return false;
        }

        // [E] dynamic/Forum_hasModerator_Person/part-*.csv: creationDate | ForumId | PersonId
        std::string hasModerator_dir = path + "dynamic/Forum_hasModerator_Person";
        std::vector<std::string> hasModerator_files = getFilesInDirectory(hasModerator_dir);
        hasModeratorMap hasModerator_map;
        if (!CSVList2Map(hasModerator_files, hasModerator_map, parseForumHasModeratorCSV2Map))
        {
            printf("Error: failed to parse hasModerator\n");
            return false;
        }

        // [E] dynamic/Forum_containerOf_Post/part-*.csv: creationDate | ForumId | PostId
        std::string containerOf_dir = path + "dynamic/Forum_containerOf_Post";
        std::vector<std::string> containerOf_files = getFilesInDirectory(containerOf_dir);
        containerOfMap containerOf_map;
        if (!CSVList2Map(containerOf_files, containerOf_map, parseForumContainerOfCSV2Map))
        {
            printf("Error: failed to parse containerOf\n");
            return false;
        }

        // [N] dynamic/Post/part-*.csv: creationDate | id | imageFile | locationIP | browserUsed | language | content | length
        std::string post_dir = path + "dynamic/Post";
        std::vector<std::string> post_files = getFilesInDirectory(post_dir);
        PostMap post_map;
        if (!CSVList2Map(post_files, post_map, parsePostCSV2Map))
        {
            printf("Error: failed to parse post\n");
            return false;
        }

        buildRangeGraphForLoadMode(
            [&]()
            {
                CompressionSchema schema = makePersonForumPostCompressionSchema(graph.person.id);
                ForumPostCompressionInput input = {
                    graph.person.id,
                    &forum_map,
                    &hasModerator_map,
                    &post_map,
                    &containerOf_map};
                CompressionPlan plan = RangeCompressor::plan(schema, input);
                graph.applyForumPostCompressionPlan(plan, forum_map, post_map);
            },
            [&]()
            {
                graph.loadForum(forum_map, hasModerator_map);
                graph.loadPost(post_map, containerOf_map);
            });

        return true;
    }

    // [E] dynamic/Forum_hasMember_Person/part-*.csv: creationDate | ForumId | PersonId
    bool parseForumHasMemberCSV2Map(const std::string &filename, hasMemberMap &map);

    bool loadHasMember(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Forum_hasMember_Person/part-*.csv: creationDate | ForumId | PersonId
        std::string hasMember_dir = path + "dynamic/Forum_hasMember_Person";
        std::vector<std::string> hasMember_files = getFilesInDirectory(hasMember_dir);
        hasMemberMap hasMember_map;
        if (!CSVList2Map(hasMember_files, hasMember_map, parseForumHasMemberCSV2Map))
        {
            printf("Error: failed to parse hasMember\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                ForumMemberCompressionPlan plan = RangeCompressor::planForumMembers(
                    graph.forum.id,
                    graph.personID2VID,
                    hasMember_map);
                graph.applyForumMemberCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadHasMember(hasMember_map);
            });

        return true;
    }

    // [E] dynamic/Forum_hasTag_Tag/part-*.csv: creationDate | ForumId | TagId
    bool parseForumHasTagCSV2Map(const std::string &filename, taggedForumMap &map);

    bool loadForumTag(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Forum_hasTag_Tag/part-*.csv: creationDate | ForumId | TagId
        std::string hasTag_dir = path + "dynamic/Forum_hasTag_Tag";
        std::vector<std::string> hasTag_files = getFilesInDirectory(hasTag_dir);
        taggedForumMap hasTag_map;
        if (!CSVList2Map(hasTag_files, hasTag_map, parseForumHasTagCSV2Map))
        {
            printf("Error: failed to parse hasTag\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                ForumTagCompressionPlan plan = RangeCompressor::planForumTags(
                    graph.tag.id,
                    graph.forumID2VID,
                    hasTag_map);
                graph.applyForumTagCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadForumTag(hasTag_map);
            });

        return true;
    }

    // [N] dynamic/Comment/part-*.csv: creationDate | id | locationIP | browserUsed | content | length
    bool parseCommentCSV2Map(const std::string &filename, CommentMap &map);
    // [E] dynamic/Comment_replyOf_Post/part-*.csv: creationDate | CommentId | PostId
    bool parseCmtReplyOfPostCSV2Map(const std::string &filename, replyOfPostMap &map);
    // [E] dynamic/Comment_replyOf_Comment/part-*.csv: creationDate | Comment1Id | Comment2Id
    bool parseCmtReplyOfCmtCSV2Map(const std::string &filename, replyOfCommentMap &map);

    bool loadComment(const std::string &path, Graph &graph)
    {
        // [N] dynamic/Comment/part-*.csv: creationDate | id | locationIP | browserUsed | content | length
        std::string comment_dir = path + "dynamic/Comment";
        std::vector<std::string> comment_files = getFilesInDirectory(comment_dir);
        CommentMap comment_map;
        if (!CSVList2Map(comment_files, comment_map, parseCommentCSV2Map))
        {
            printf("Error: failed to parse comment\n");
            return false;
        }
        // [E] dynamic/Comment_replyOf_Post/part-*.csv: creationDate | CommentId | PostId
        std::string replyOfPost_dir = path + "dynamic/Comment_replyOf_Post";
        std::vector<std::string> replyOfPost_files = getFilesInDirectory(replyOfPost_dir);
        replyOfPostMap replyOfPost_map;
        if (!CSVList2Map(replyOfPost_files, replyOfPost_map, parseCmtReplyOfPostCSV2Map))
        {
            printf("Error: failed to parse replyOfPost\n");
            return false;
        }
        // [E] dynamic/Comment_replyOf_Comment/part-*.csv: creationDate | Comment1Id | Comment2Id
        std::string replyOfComment_dir = path + "dynamic/Comment_replyOf_Comment";
        std::vector<std::string> replyOfComment_files = getFilesInDirectory(replyOfComment_dir);
        replyOfCommentMap replyOfComment_map;
        if (!CSVList2Map(replyOfComment_files, replyOfComment_map, parseCmtReplyOfCmtCSV2Map))
        {
            printf("Error: failed to parse replyOfComment\n");
            return false;
        }

        buildRangeGraphForLoadMode(
            [&]()
            {
                CommentCompressionPlan plan = RangeCompressor::planComment(
                    graph.post.id,
                    graph.postForum,
                    replyOfPost_map,
                    replyOfComment_map);
                graph.applyCommentCompressionPlan(plan, comment_map);
            },
            [&]()
            {
                graph.loadComment(comment_map, replyOfPost_map, replyOfComment_map);
            });

        return true;
    }

    // [E] dynamic/Post_hasCreator_Person/part-*.csv: creationDate | PostId | PersonId
    // [E] dynamic/Comment_hasCreator_Person/part-*.csv: creationDate | CommentId | PersonId
    bool parseMsgHasCreatorCSV2Map(const std::string &filename, createMap &map);

    bool loadPostCreator(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Post_hasCreator_Person/part-*.csv: creationDate | PostId | PersonId
        std::string hasCreator_dir = path + "dynamic/Post_hasCreator_Person";
        std::vector<std::string> hasCreator_files = getFilesInDirectory(hasCreator_dir);
        createMap create_map;
        if (!CSVList2Map(hasCreator_files, create_map, parseMsgHasCreatorCSV2Map))
        {
            printf("Error: failed to parse hasCreator\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageCreatorCompressionPlan plan = RangeCompressor::planMessageCreator(
                    graph.person.id,
                    graph.post.id,
                    graph.postID2VID,
                    create_map);
                graph.applyPostCreatorCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadPostCreator(create_map);
            });

        return true;
    }

    bool loadCommentCreator(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Comment_hasCreator_Person/part-*.csv: creationDate | CommentId | PersonId
        std::string hasCreator_dir = path + "dynamic/Comment_hasCreator_Person";
        std::vector<std::string> hasCreator_files = getFilesInDirectory(hasCreator_dir);
        createMap create_map;
        if (!CSVList2Map(hasCreator_files, create_map, parseMsgHasCreatorCSV2Map))
        {
            printf("Error: failed to parse hasCreator\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageCreatorCompressionPlan plan = RangeCompressor::planMessageCreator(
                    graph.person.id,
                    graph.comment.id,
                    graph.commentID2VID,
                    create_map);
                graph.applyCommentCreatorCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadCommentCreator(create_map);
            });

        return true;
    }

    // [E] dynamic/Post_hasTag_Tag/part-*.csv: creationDate | PostId | TagId
    bool parsePostHasTagCSV2Map(const std::string &filename, msgHasTagMap &map, taggedMsgMap &tagged_map);

    bool loadPostTag(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Post_hasTag_Tag/part-*.csv: creationDate | PostId | TagId
        std::string hasTag_dir = path + "dynamic/Post_hasTag_Tag";
        std::vector<std::string> hasTag_files = getFilesInDirectory(hasTag_dir);
        msgHasTagMap hasTag_map;
        taggedMsgMap tagged_map;
        if (!CSVList2Map(hasTag_files, hasTag_map, parsePostHasTagCSV2Map, tagged_map))
        {
            printf("Error: failed to parse hasTag\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageTagCompressionPlan plan = RangeCompressor::planMessageTags(
                    graph.post.id,
                    graph.tag.id,
                    graph.postID2VID,
                    graph.tagID2VID,
                    hasTag_map,
                    tagged_map);
                graph.applyPostTagCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadPostTag(hasTag_map, tagged_map);
            });

        return true;
    }

    // [E] dynamic/Comment_hasTag_Tag/part-*.csv: creationDate | CommentId | TagId
    bool parseCommentHasTagCSV2Map(const std::string &filename, msgHasTagMap &map, taggedMsgMap &tagged_map);

    bool loadCommentTag(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Comment_hasTag_Tag/part-*.csv: creationDate | CommentId | TagId
        std::string hasTag_dir = path + "dynamic/Comment_hasTag_Tag";
        std::vector<std::string> hasTag_files = getFilesInDirectory(hasTag_dir);
        msgHasTagMap hasTag_map;
        taggedMsgMap tagged_map;
        if (!CSVList2Map(hasTag_files, hasTag_map, parseCommentHasTagCSV2Map, tagged_map))
        {
            printf("Error: failed to parse hasTag\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageTagCompressionPlan plan = RangeCompressor::planMessageTags(
                    graph.comment.id,
                    graph.tag.id,
                    graph.commentID2VID,
                    graph.tagID2VID,
                    hasTag_map,
                    tagged_map);
                graph.applyCommentTagCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadCommentTag(hasTag_map, tagged_map);
            });

        return true;
    }

    // [E] dynamic/Person_likes_Post/part-*.csv creationDate | PersonId | PostId
    // [E] dynamic/Person_likes_Comment/part-*.csv creationDate | PersonId | CommentId
    bool parsePersonLikesCSV2Map(const std::string &filename, likesMap &map, likersMap &likers_map);

    bool loadLikesPost(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Person_likes_Post/part-*.csv creationDate | PersonId | PostId
        std::string likes_dir = path + "dynamic/Person_likes_Post";
        std::vector<std::string> likes_files = getFilesInDirectory(likes_dir);
        likesMap likesPost_map;
        likersMap postLikers_map;
        if (!CSVList2Map(likes_files, likesPost_map, parsePersonLikesCSV2Map, postLikers_map))
        {
            printf("Error: failed to parse likesPost\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageLikesCompressionPlan plan = RangeCompressor::planMessageLikes(
                    graph.person.id,
                    graph.post.id,
                    graph.personID2VID,
                    graph.postID2VID,
                    likesPost_map,
                    postLikers_map);
                graph.applyPostLikesCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadLikesPost(likesPost_map, postLikers_map);
            });

        return true;
    }

    bool loadLikesComment(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Person_likes_Comment/part-*.csv creationDate | PersonId | CommentId
        std::string likes_dir = path + "dynamic/Person_likes_Comment";
        std::vector<std::string> likes_files = getFilesInDirectory(likes_dir);
        likesMap likesComment_map;
        likersMap cmtLikers_map;
        if (!CSVList2Map(likes_files, likesComment_map, parsePersonLikesCSV2Map, cmtLikers_map))
        {
            printf("Error: failed to parse likesComment\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageLikesCompressionPlan plan = RangeCompressor::planMessageLikes(
                    graph.person.id,
                    graph.comment.id,
                    graph.personID2VID,
                    graph.commentID2VID,
                    likesComment_map,
                    cmtLikers_map);
                graph.applyCommentLikesCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadLikesComment(likesComment_map, cmtLikers_map);
            });

        return true;
    }

    // [E] dynamic/Post_isLocatedIn_Country.csv: creationDate | PostId | CountryId
    // [E] dynamic/Comment_isLocatedIn_Country/part-*.csv: creationDate | CommentId | CountryId
    bool parseMsgIsLocatedInCSV2Map(const std::string &filename, msgInCountryMap &map);

    bool loadPostLocation(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Post_isLocatedIn_Country.csv: creationDate | PostId | CountryId
        std::string location_dir = path + "dynamic/Post_isLocatedIn_Country";
        std::vector<std::string> location_files = getFilesInDirectory(location_dir);
        msgInCountryMap location_map;
        if (!CSVList2Map(location_files, location_map, parseMsgIsLocatedInCSV2Map))
        {
            printf("Error: failed to parse Post_isLocatedIn_Country\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageLocationCompressionPlan plan = RangeCompressor::planMessageLocations(
                    graph.country.id,
                    graph.postID2VID,
                    location_map);
                graph.applyPostLocationCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadPostLocation(location_map);
            });

        return true;
    }

    bool loadCommentLocation(const std::string &path, Graph &graph)
    {
        // [E] dynamic/Comment_isLocatedIn_Country/part-*.csv: creationDate | CommentId | CountryId
        std::string location_dir = path + "dynamic/Comment_isLocatedIn_Country";
        std::vector<std::string> location_files = getFilesInDirectory(location_dir);
        msgInCountryMap location_map;
        if (!CSVList2Map(location_files, location_map, parseMsgIsLocatedInCSV2Map))
        {
            printf("Error: failed to parse Post_isLocatedIn_Country\n");
            return false;
        }

        buildGraphForLoadMode(
            [&]()
            {
                MessageLocationCompressionPlan plan = RangeCompressor::planMessageLocations(
                    graph.country.id,
                    graph.commentID2VID,
                    location_map);
                graph.applyCommentLocationCompressionPlan(plan);
            },
            [&]()
            {
                graph.loadCommentLocation(location_map);
            });

        return true;
    }

    // Define a variadic template for the parse function
    template <typename Map, typename... Args>
    bool CSVList2Map(const std::vector<std::string> &filepaths,
                     Map &map,
                     bool (*parseFunc)(const std::string &, Map &, Args &...),
                     Args &...args)
    {
        ScopedGraphLoadPhase timer(GraphLoadPhase::CsvParse);
        if (filepaths.empty())
        {
            std::cerr << "No CSV input files found" << std::endl;
            return false;
        }
        for (const auto &filepath : filepaths)
        {
            if (!parseFunc(filepath, map, args...))
            {
                std::cerr << "Failed to parse " << filepath << std::endl;
                return false;
            }
        }
        return true;
    }

    /**
     * Reads a CSV file and processes each line using a provided function.
     *
     * @param filename The path to the CSV file.
     * @param processLine The function to process each line of the CSV file.
     * @param expectedFields The expected number of fields in each line.
     * @return True if the CSV file was successfully read and processed, false otherwise.
     */
    inline bool parsePipeDelimitedLine(const std::string &line, std::vector<std::string> &fields)
    {
        fields.clear();
        std::string field;
        bool in_quotes = false;

        for (size_t index = 0; index < line.size(); ++index)
        {
            const char value = line[index];
            if (value == '"')
            {
                if (in_quotes && index + 1 < line.size() && line[index + 1] == '"')
                {
                    field.push_back('"');
                    ++index;
                }
                else if (in_quotes)
                {
                    in_quotes = false;
                }
                else if (field.empty())
                {
                    in_quotes = true;
                }
                else
                {
                    field.push_back(value);
                }
            }
            else if (value == '|' && !in_quotes)
            {
                fields.push_back(std::move(field));
                field.clear();
            }
            else if (value != '\r')
            {
                field.push_back(value);
            }
        }

        if (in_quotes)
        {
            return false;
        }
        fields.push_back(std::move(field));
        return true;
    }

    inline bool isCsvHeader(const std::vector<std::string> &fields)
    {
        if (fields.empty() || fields.front().empty())
        {
            return true;
        }
        const std::string &first = fields.front();
        const bool id_suffix = first.size() >= 2 && first.compare(first.size() - 2, 2, "Id") == 0;
        if (first == "id" || first == "creationDate" || id_suffix)
        {
            return true;
        }

        static const std::vector<std::string> parameter_type_suffixes = {
            ":ID", ":STRING", ":STRING[]", ":DATE", ":DATETIME",
            ":INT", ":LONG", ":FLOAT", ":DOUBLE", ":BOOLEAN"};
        return std::all_of(fields.begin(), fields.end(), [&](const std::string &field)
                           {
                               return std::any_of(parameter_type_suffixes.begin(), parameter_type_suffixes.end(),
                                                  [&](const std::string &suffix)
                                                  {
                                                      return field.size() >= suffix.size() &&
                                                             field.compare(field.size() - suffix.size(), suffix.size(), suffix) == 0;
                                                  });
                           });
    }

    bool readCSVFile(const std::string &filename,
                     std::function<bool(const std::vector<std::string> &)> processLine,
                     size_t expectedFields)
    {
        std::ifstream file(filename, std::ios::in | std::ios::binary);
        if (!file.is_open())
        {
            std::cerr << "Failed to open CSV file: " << filename << std::endl;
            return false;
        }

        try
        {
            boost::iostreams::filtering_istream input;
            const bool is_gzip = filename.size() >= 3 && filename.compare(filename.size() - 3, 3, ".gz") == 0;
            if (is_gzip)
            {
                input.push(boost::iostreams::gzip_decompressor());
            }
            input.push(file);

            std::string line;
            size_t line_number = 0;
            bool first_record = true;
            while (std::getline(input, line))
            {
                ++line_number;
                if (line.empty())
                {
                    continue;
                }

                std::vector<std::string> fields;
                const bool quoted_record = !line.empty() && line.front() == '"';
                bool parsed = true;
                if (quoted_record)
                {
                    parsed = parsePipeDelimitedLine(line, fields);
                }
                else
                {
                    fields = split(line, '|');
                }
                if (!parsed || fields.size() < expectedFields)
                {
                    std::cerr << "Invalid CSV format in " << filename << " at line " << line_number << std::endl;
                    return false;
                }
                bool skip_first_record = false;
                if (first_record)
                {
                    const CsvHeaderMode header_mode = activeCsvHeaderMode();
                    skip_first_record = header_mode == CsvHeaderMode::SkipFirstLine ||
                                        (header_mode == CsvHeaderMode::Auto && isCsvHeader(fields));
                }
                if (first_record && skip_first_record)
                {
                    first_record = false;
                    continue;
                }
                first_record = false;

                try
                {
                    if (!processLine(fields))
                    {
                        return false;
                    }
                }
                catch (const std::exception &error)
                {
                    std::cerr << "Failed to parse " << filename << " at line " << line_number
                              << ": " << error.what() << std::endl;
                    return false;
                }
            }
        }
        catch (const std::exception &error)
        {
            std::cerr << "Failed to read CSV file " << filename << ": " << error.what() << std::endl;
            return false;
        }
        return true;
    }

    // [N] static/Place/part-*.csv: id | name | url | type
    bool parsePlaceCSV2Map(const std::string &filename, PlaceMap &map, IDVec &continent_id)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID id = stoID(fields[0]);
            LongString name = fields[1];
            LongString url = fields[2];
            PlaceType type = stoPlaceType(fields[3]);
            map[id] = {name, url, type};
            if (type == PlaceType::Continent)
            {
                continent_id.push_back(id);
            }
            return true;
        };
        return readCSVFile(filename, processLine, 4);
    }

    // [E] static/Place_isPartOf_Place/part-*.csv: Place1Id | Place2Id
    bool parsePlaceIsPartOfCSV2Map(const std::string &filename, isPartOfMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID Place1Id = stoID(fields[0]);
            ID Place2Id = stoID(fields[1]);
            map[Place2Id].push_back(Place1Id);
            return true;
        };
        return readCSVFile(filename, processLine, 2);
    }

    // [N] static/Organisation/part-*.csv: id | type | name | url
    bool parseOrgCSV2Map(const std::string &filename, OrgMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID id = stoID(fields[0]);
            OrgType type = stoOrgType(fields[1]);
            LongString name = fields[2];
            LongString url = fields[3];
            map[id] = {type, name, url};
            return true;
        };
        return readCSVFile(filename, processLine, 4);
    }

    // [E] static/Organisation_isLocatedIn_Place/part-*.csv: OrganisationId | PlaceId
    bool parseOrgIsLocatedInCSV2Map(const std::string &filename, orgLocatedInMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID OrganisationId = stoID(fields[0]);
            ID PlaceId = stoID(fields[1]);
            map[PlaceId].push_back(OrganisationId);
            return true;
        };
        return readCSVFile(filename, processLine, 2);
    }

    // [N] static/TagClass/part-*.csv: id | name | url
    bool parseTagClassCSV2Map(const std::string &filename, TagClassMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID id = stoID(fields[0]);
            LongString name = fields[1];
            LongString url = fields[2];
            map[id] = {name, url};
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] static/TagClass_isSubclassOf_TagClass/part-*.csv: TagClass1Id | TagClass2Id
    bool parseTagClassIsSubclassOfCSV2Map(const std::string &filename, isSubclassOfMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID TagClass1Id = stoID(fields[0]);
            ID TagClass2Id = stoID(fields[1]);
            map[TagClass2Id].push_back(TagClass1Id);
            return true;
        };
        return readCSVFile(filename, processLine, 2);
    }

    // [N] static/Tag/part-*.csv: id | name | url
    bool parseTagCSV2Map(const std::string &filename, TagMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID id = stoID(fields[0]);
            LongString name = fields[1];
            LongString url = fields[2];
            map[id] = {name, url};
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] static/Tag_hasType_TagClass/part-*.csv: TagId | TagClassId
    bool parseTagHasTypeCSV2Map(const std::string &filename, hasTypeMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            ID TagId = stoID(fields[0]);
            ID TagClassId = stoID(fields[1]);
            map[TagClassId].push_back(TagId);
            return true;
        };
        return readCSVFile(filename, processLine, 2);
    }

    // [N] dynamic/Person/part-*.csv: creationDate | id | firstName | lastName | gender | birthday | locationIP | browserUsed | language | email
    bool parsePersonCSV2Map(const std::string &filename, PersonMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID id = stoID(fields[1]);
            String firstName = fields[2];
            String lastName = fields[3];
            String gender = fields[4];
            Date birthday = stoDate(fields[5]);
            String locationIP = fields[6];
            String browserUsed = fields[7];
            String language = fields[8];
            LongString email = fields[9];
            map[id] = {creationDate, firstName, lastName, gender, birthday, locationIP, browserUsed, language, email};
            return true;
        };
        return readCSVFile(filename, processLine, 10);
    }

    // [E] dynamic/Person_hasInterest_Tag/part-*.csv: creationDate | personId | interestId
    bool parsePersonHasInterestCSV2Map(const std::string &filename, hasInterestMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID personId = stoID(fields[1]);
            ID interestId = stoID(fields[2]);
            map[interestId].PersonId.push_back(personId);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Person_isLocatedIn_City/part-*.csv: creationDate | PersonId | CityId
    bool parsePersonIsLocatedInCSV2Map(const std::string &filename, isLocatedInMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID PersonId = stoID(fields[1]);
            ID CityId = stoID(fields[2]);
            map[CityId].PersonId.push_back(PersonId);
            // map[CityId].creationDate.push_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Person_knows_Person/part-*.csv: creationDate | Person1Id | Person2Id
    bool parsePersonKnowsCSV2Map(const std::string &filename, knowsMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID Person1Id = stoID(fields[1]);
            ID Person2Id = stoID(fields[2]);
            map[Person1Id].PersonId.push_back(Person2Id);
            map[Person1Id].creationDate.push_back(creationDate);
            map[Person2Id].PersonId.push_back(Person1Id);
            map[Person2Id].creationDate.push_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Person_studyAt_University/part-*.csv: creationDate | PersonId | UniversityId | classYear
    bool parsePersonStudyAtCSV2Map(const std::string &filename, univStuMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID PersonId = stoID(fields[1]);
            ID UniversityId = stoID(fields[2]);
            uint32_t classYear = stoi(fields[3]);
            map[UniversityId].PersonId.push_back(PersonId);
            map[UniversityId].classYear.push_back(classYear);
            return true;
        };
        return readCSVFile(filename, processLine, 4);
    }

    // [E] dynamic/Person_workAt_Company/part-*.csv: creationDate | PersonId | CompanyId | workFrom
    bool parsePersonWorkAtCSV2Map(const std::string &filename, compWorkerMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID PersonId = stoID(fields[1]);
            ID CompanyId = stoID(fields[2]);
            uint32_t workFrom = stoi(fields[3]);
            map[CompanyId].PersonId.push_back(PersonId);
            map[CompanyId].workFrom.push_back(workFrom);
            return true;
        };
        return readCSVFile(filename, processLine, 4);
    }
    // [N] dynamic/Forum/part-*.csv: creationDate | id | title
    bool parseForumCSV2Map(const std::string &filename, ForumMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID id = stoID(fields[1]);
            LongString title = fields[2];
            map[id] = {creationDate, title};
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Forum_containerOf_Post/part-*.csv: creationDate | ForumId | PostId
    bool parseForumContainerOfCSV2Map(const std::string &filename, containerOfMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID ForumId = stoID(fields[1]);
            ID PostId = stoID(fields[2]);
            map[ForumId].PostId.emplace_back(PostId);
            map[ForumId].creationDate.emplace_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Forum_hasMember_Person/part-*.csv: creationDate | ForumId | PersonId
    bool parseForumHasMemberCSV2Map(const std::string &filename, hasMemberMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID ForumId = stoID(fields[1]);
            ID PersonId = stoID(fields[2]);
            map[ForumId].PersonId.push_back(PersonId);
            map[ForumId].creationDate.push_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Forum_hasModerator_Person/part-*.csv: creationDate | ForumId | PersonId
    bool parseForumHasModeratorCSV2Map(const std::string &filename, hasModeratorMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID ForumId = stoID(fields[1]);
            ID PersonId = stoID(fields[2]);
            map[PersonId].ForumId.push_back(ForumId);
            map[PersonId].creationDate.push_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Forum_hasTag_Tag/part-*.csv: creationDate | ForumId | TagId
    bool parseForumHasTagCSV2Map(const std::string &filename, taggedForumMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID ForumId = stoID(fields[1]);
            ID TagId = stoID(fields[2]);
            map[TagId].ForumId.emplace_back(ForumId);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [N] dynamic/Post/part-*.csv: creationDate | id | imageFile | locationIP | browserUsed | language | content | length
    bool parsePostCSV2Map(const std::string &filename, PostMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID id = stoID(fields[1]);
            String imageFile = fields[2];
            String locationIP = fields[3];
            String browserUsed = fields[4];
            String language = fields[5];
            Text content = fields[6];
            uint32_t length = stoi(fields[7]);
            map[id] = {creationDate, imageFile, locationIP, browserUsed, language, content, length};
            return true;
        };
        return readCSVFile(filename, processLine, 8);
    }

    // [N] dynamic/Comment/part-*.csv: creationDate | id | locationIP | browserUsed | content | length
    bool parseCommentCSV2Map(const std::string &filename, CommentMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID id = stoID(fields[1]);
            String locationIP = fields[2];
            String browserUsed = fields[3];
            Text content = fields[4];
            uint32_t length = stoi(fields[5]);
            map[id] = {creationDate, locationIP, browserUsed, content, length};
            return true;
        };
        return readCSVFile(filename, processLine, 6);
    }

    // [E] dynamic/Comment_replyOf_Post/part-*.csv: creationDate | CommentId | PostId
    bool parseCmtReplyOfPostCSV2Map(const std::string &filename, replyOfPostMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID CommentId = stoID(fields[1]);
            ID PostId = stoID(fields[2]);
            map[PostId].CommentId.push_back(CommentId);
            map[PostId].creationDate.push_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Comment_replyOf_Comment/part-*.csv: creationDate | Comment1Id | Comment2Id
    bool parseCmtReplyOfCmtCSV2Map(const std::string &filename, replyOfCommentMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID Comment1Id = stoID(fields[1]);
            ID Comment2Id = stoID(fields[2]);
            map[Comment2Id].CommentId.push_back(Comment1Id);
            map[Comment2Id].creationDate.push_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Post_hasCreator_Person/part-*.csv: creationDate | PostId | PersonId
    // [E] dynamic/Comment_hasCreator_Person/part-*.csv: creationDate | CommentId | PersonId
    bool parseMsgHasCreatorCSV2Map(const std::string &filename, createMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID MsgId = stoID(fields[1]);
            ID PersonId = stoID(fields[2]);
            map[PersonId].MsgId.push_back(MsgId);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Post_hasTag_Tag/part-*.csv: creationDate | PostId | TagId
    bool parsePostHasTagCSV2Map(const std::string &filename, msgHasTagMap &map, taggedMsgMap &tagged_map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID PostId = stoID(fields[1]);
            ID TagId = stoID(fields[2]);
            map[PostId].TagId.emplace_back(TagId);
            // map[PostId].creationDate.emplace_back(creationDate);
            tagged_map[TagId].MsgId.emplace_back(PostId);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Comment_hasTag_Tag/part-*.csv: creationDate | CommentId | TagId
    bool parseCommentHasTagCSV2Map(const std::string &filename, msgHasTagMap &map, taggedMsgMap &tagged_map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID CommentId = stoID(fields[1]);
            ID TagId = stoID(fields[2]);
            map[CommentId].TagId.emplace_back(TagId);
            // map[CommentId].creationDate.emplace_back(creationDate);
            tagged_map[TagId].MsgId.emplace_back(CommentId);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Post_isLocatedIn_Country.csv: creationDate | PostId | CountryId
    // [E] dynamic/Comment_isLocatedIn_Country/part-*.csv: creationDate | CommentId | CountryId
    bool parseMsgIsLocatedInCSV2Map(const std::string &filename, msgInCountryMap &map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            // DateTime creationDate = stoDateTime(fields[0]);
            ID MsgId = stoID(fields[1]);
            ID CountryId = stoID(fields[2]);
            map[CountryId].MsgId.emplace_back(MsgId);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }

    // [E] dynamic/Person_likes_Post/part-*.csv creationDate | PersonId | PostId
    // [E] dynamic/Person_likes_Comment/part-*.csv creationDate | PersonId | CommentId
    bool parsePersonLikesCSV2Map(const std::string &filename, likesMap &map, likersMap &likers_map)
    {
        auto processLine = [&](const std::vector<std::string> &fields)
        {
            DateTime creationDate = stoDateTime(fields[0]);
            ID PersonId = stoID(fields[1]);
            ID MsgId = stoID(fields[2]);
            map[PersonId].MsgId.emplace_back(MsgId);
            map[PersonId].creationDate.emplace_back(creationDate);
            likers_map[MsgId].PersonId.emplace_back(PersonId);
            likers_map[MsgId].creationDate.emplace_back(creationDate);
            return true;
        };
        return readCSVFile(filename, processLine, 3);
    }
} // namespace BI
