#pragma once
#include "range_compressor.h"

namespace BI
{

    /* Class Graph */
    class Graph
    {
    private:
        // Add a VertexAttr(name, url) to the vertex
        void addVertexAttr(Vertex &vertex, const VertexAttr &attr)
        {
            // Add name, url to StrPack
            vertex.name.addStr(attr.name);
            vertex.url.addStr(attr.url);
        }

        // Add a PlaceAttr to the place
        void addPlaceAttr(Place &place, const PlaceAttr &attr)
        {
            // Add name to StrPack
            place.name.addStr(attr.name);
            // Add url to StrPack
            place.url.addStr(attr.url);
        }

        // Add a Place to the graph
        void addPlace(Place &place, const ID &id, const PlaceAttr &attr)
        {
            VID vid = place.id.size();
            placeID2VID[id] = vid;
            place.id.push_back(id);
            addPlaceAttr(place, attr);
            placeMap[attr.name] = vid;
        }

        // Add a OrgAttr to the org
        void addOrgAttr(Vertex &org, const VertexAttr &attr)
        {
            addVertexAttr(org, attr);
        }

        // Add a Org to the graph
        void addOrg(Vertex &org, const ID &id, const VertexAttr &attr)
        {
            VID vid = org.id.size();
            orgID2VID[id] = vid;
            org.id.push_back(id);
            addOrgAttr(org, attr);
            VID vid_check;
            // Note that if there are multiple orgs with the same name,
            // only first one will be added to the graph.
            if (!getHashMapValue(orgMap, attr.name, vid_check))
            {
                orgMap[attr.name] = vid;
            }
        }

        // Add a TagClassAttr to the tagClass
        void addTagClassAttr(TagClass &tagClass, const TagClassAttr &attr)
        {
            addVertexAttr(tagClass, attr);
        }

        // Add a TagClass to the graph
        void addTagClass(const ID &id, const TagClassAttr &attr)
        {
            VID vid = tagClass.id.size();
            tagClassID2VID[id] = vid;
            tagClass.id.push_back(id);
            addTagClassAttr(tagClass, attr);
            tagClassMap[attr.name] = vid;
        }

        // Add a TagAttr to the tag
        void addTagAttr(Tag &tag, const TagAttr &attr)
        {
            addVertexAttr(tag, attr);
        }

        // Add name -> TagVid to the tagMap
        void addTagMap(std::string name, const VID &tagVid)
        {
            tagMap[name] = tagVid;
        }

        // Add a Tag to the graph
        void addTag(const ID &id, const TagAttr &attr)
        {
            VID vid = tag.id.size();
            tagID2VID[id] = vid;
            tag.id.push_back(id);
            addTagAttr(tag, attr);
            addTagMap(attr.name, vid);
        }

        // Add a PersonAttr to the person
        void addPersonAttr(const PersonAttr &attr)
        {
            // Add creationDate to DateTimeVec
            person.creationDate.push_back(attr.creationDate);
            // Add firstName, lastName, gender to StrPack
            person.firstName.addStr(attr.firstName);
            person.lastName.addStr(attr.lastName);
            person.gender.addStr(attr.gender);
            // Add birthday to DateVec
            person.birthday.push_back(attr.birthday);
            // Add email to StrPack
            person.email.addStr(attr.email);
            // Add speaks to StrPack
            // person.speaks.addStr(attr.language);
            auto speaksVec = split(attr.language, ';');
            VIDVec speaksVids;
            for (auto &s : speaksVec)
            {
                VID vid;
                if (getHashMapValue(languageMap, s, vid))
                {
                    speaksVids.emplace_back(vid);
                }
                else
                {
                    vid = language.size();
                    language.addLanguage(s);
                    languageMap[s] = vid;
                    speaksVids.emplace_back(vid);
                }
            }
            person.speaks.addValue(speaksVids);
            // Add browserUsed, locationIP to StrPack
            person.browserUsed.addStr(attr.browserUsed);
            person.locationIP.addStr(attr.locationIP);
        }

        // Add a Person to the graph
        void addPerson(const ID &id, const PersonAttr &attr)
        {
            VID vid = person.id.size();
            personID2VID[id] = vid;
            person.id.push_back(id);
            addPersonAttr(attr);
        }

        // Add a ForumAttr to the forum
        void addForumAttr(const ForumAttr &attr)
        {
            // Add creationDate to DateTimeVec
            forum.creationDate.push_back(attr.creationDate);
            // Add title to StrPack
            forum.title.addStr(attr.title);
        }

        // Add a Forum to the graph
        void addForum(const ID &id, const ForumAttr &attr)
        {
            VID vid = forum.id.size();
            forumID2VID[id] = vid;
            forum.id.push_back(id);
            addForumAttr(attr);
        }

        // Add a MsgAttr to the message
        void addMsgAttr(Msg &msg, const MsgAttr &attr)
        {
            // Add creationDate to DateTimeVec
            msg.creationDate.emplace_back(attr.creationDate);
            // Add browserUsed, locationIP to StrPack
            msg.browserUsed.addStr(attr.browserUsed);
            msg.locationIP.addStr(attr.locationIP);
            // Add content to TextPack
            msg.content.addStr(attr.content);
            // Add length to vector
            msg.length.emplace_back(attr.length);
        }

        // Add a Msg hasTag edge to the graph
        void addMsgHasTag(EdgePack &msgTag, msgHasTagMap &postHasTag_map, Msg &msg, uint32_t &maxTagNum)
        {
            maxTagNum = 0;
            auto msgNum = msg.id.size();
            for (VID vid = 0; vid < msgNum; ++vid)
            {
                const auto &msgId = msg.id[vid];
                hasTagAttr hasTag;
                VIDVec tagVIds;
                if (getHashMapValue(postHasTag_map, msgId, hasTag))
                {
                    for (auto &tagId : hasTag.TagId)
                    {
                        tagVIds.emplace_back(tagID2VID[tagId]);
                    }
                    // Sort the tagVIds before adding
                    std::sort(tagVIds.begin(), tagVIds.end());
                    // msgTag.addMap(vid, tagVIds); // EdgeMap
                }
                msgTag.addValue(tagVIds); // EdgePack
                maxTagNum = std::max(maxTagNum, uint32_t(tagVIds.size()));
            }
        }

        // Add a Msg hasTag edge(inverse) to the graph
        void addMsgHasTagInv(EdgePack &taggedMsg, taggedMsgMap &taggedMsgMap, ID2VIDMap &msgID2VID, uint32_t &maxtaggedMsgNum)
        {
            maxtaggedMsgNum = 0;
            for (VID vid = 0; vid < tagNum; ++vid)
            {
                const auto &tagId = tag.id[vid];
                taggedMsgAttr tagPostAttr;
                VIDVec msgVids;
                if (getHashMapValue(taggedMsgMap, tagId, tagPostAttr))
                {
                    for (auto i = 0; i < tagPostAttr.MsgId.size(); i++)
                    {
                        auto msgId = tagPostAttr.MsgId[i];
                        msgVids.emplace_back(msgID2VID[msgId]);
                    }
                    // Sort the msgVIds before adding
                    std::sort(msgVids.begin(), msgVids.end());
                }
                taggedMsg.addValue(msgVids);
                maxtaggedMsgNum = std::max(maxtaggedMsgNum, uint32_t(msgVids.size()));
            }
        }

        // Add Msg_isLocatedIn_Country edges to the graph
        void addMsgLocation(EdgePack &cntyMsg, msgInCountryMap &msgInCntyMap, ID2VIDMap &msgID2VID)
        {
            for (VID vid = 0; vid < countryNum; ++vid)
            {
                const auto &cntyId = country.id[vid];
                msgInCountryAttr msgLocation;
                VIDVec msgVids;
                if (getHashMapValue(msgInCntyMap, cntyId, msgLocation))
                {
                    for (auto i = 0; i < msgLocation.MsgId.size(); i++)
                    {
                        auto msgId = msgLocation.MsgId[i];
                        msgVids.emplace_back(msgID2VID[msgId]);
                    }
                }
                cntyMsg.addValue(msgVids);
            }
        }

        // Add a PostAttr to the post
        void addPostAttr(const PostAttr &attr)
        {
            addMsgAttr(post, attr);
            // Add imageFile, language to StrPack
            post.imageFile.addStr(attr.imageFile);
            // post.language.addStr(attr.language);
            VID vid;
            if (getHashMapValue(languageMap, attr.language, vid))
            {
                post.language.emplace_back(vid);
            }
            else // empty language
            {
                // printf("Warning: Language \"%s\" not found\n", attr.language.c_str());
                vid = language.size();
                language.addLanguage(attr.language);
                languageMap[attr.language] = vid;
                post.language.emplace_back(vid);
            }
        }

        // Add a Post to the graph
        void addPost(const ID &id, const PostAttr &attr)
        {
            VID vid = post.id.size();
            postID2VID[id] = vid;
            post.id.push_back(id);
            addPostAttr(attr);
        }

        // Add a CommentAttr to the comment
        void addCommentAttr(const CommentAttr &attr)
        {
            addMsgAttr(comment, attr);
        }

        // Add a Comment to the graph
        void addComment(const ID &id, const CommentAttr &attr)
        {
            VID vid = comment.id.size();
            commentID2VID[id] = vid;
            comment.id.push_back(id);
            addCommentAttr(attr);
        }

        // Add a sub-comment to the graph(now just the number of sub-comments)
        void addSubCmt(const ID &id, const uint32_t &num)
        {
            VID vid = commentID2VID[id];
            // cmtSubCmtNum[vid] = num;
        }

        template <typename Vec>
        static size_t bytesForVector(const Vec &vec)
        {
            return vec.size() * sizeof(typename Vec::value_type);
        }

        static size_t bytesForRangeIndex(const RangeIndex &range)
        {
            return bytesForVector(range.offset);
        }

        static size_t bytesForEdgePack(const EdgePack &edge)
        {
            return bytesForVector(edge.offset) + bytesForVector(edge.value);
        }

        void resetPlaceOrgPersonSegment()
        {
            continent = Vertex();
            country = Vertex();
            city = Vertex();
            continentNum = 0;
            countryNum = 0;
            cityNum = 0;
            placeID2VID.clear();
            contCountry = RangeIndex();
            cntyCity = RangeIndex();
            cntyCityNaive = EdgePack();
            placeMap.clear();

            company = Vertex();
            university = Vertex();
            companyNum = 0;
            univNum = 0;
            orgID2VID.clear();
            cntyCompany = RangeIndex();
            cityUniv = RangeIndex();
            orgMap.clear();

            language = Language();
            languageMap.clear();
            person = Person();
            personNum = 0;
            personID2VID.clear();
            cityPerson = RangeIndex();
            cityPersonNaive = EdgePack();
        }

        void resetTagSegment()
        {
            tag = Vertex();
            tagNum = 0;
            tagID2VID.clear();
            tagClassTag = RangeIndex();
            tagClassTagNaive = EdgePack();
            tagMap.clear();
        }

        void resetForumPostSegment()
        {
            forum = Forum();
            forumNum = 0;
            forumID2VID.clear();
            perModForum = RangeIndex();
            perModForumNaive = EdgePack();
            forumPost = RangeIndex();
            forumPostNaive = EdgePack();
            forumPerson = EdgeDatePack();
            taggedForum = EdgePack();

            post = Post();
            postNum = 0;
            postID2VID.clear();
            postForum.clear();
            postCmt = RangeNumMap();
            personPost = EdgePack();
            postCreator.clear();
            likesPost = EdgeDatePack();
            postLikers = EdgeDatePack();
            postTag = EdgePack();
            taggedPost = EdgePack();
            cntyPost = EdgePack();
            maxPostTagNum = 0;
            maxtaggedPostNum = 0;
        }

        void resetCommentSegment()
        {
            comment = Comment();
            commentNum = 0;
            commentID2VID.clear();
            cmtForum.clear();
            cmtSubCmt = RangeNumMap();
            postCmt = RangeNumMap();
            personCmt = EdgePack();
            cmtCreator.clear();
            likesCmt = EdgeDatePack();
            cmtLikers = EdgeDatePack();
            cmtTag = EdgePack();
            taggedCmt = EdgePack();
            cntyCmt = EdgePack();
            maxCmtTagNum = 0;
            maxtaggedCmtNum = 0;
        }

    public:
        Vertex continent, country, city;
        VID continentNum = 0, countryNum = 0, cityNum = 0;
        ID2VIDMap placeID2VID;
        // align: range of target vids: [off[vid], off[vid+1]) -> [,) isPartOf ...
        RangeIndex contCountry, cntyCity;
        // align: range of target vids: [off[vid], off[vid+1]) + value
        EdgePack cntyCityNaive;
        // placeMap: { name -> PlaceVid }
        Name2VIDMap placeMap;

        Vertex company, university;
        VID companyNum = 0, univNum = 0;
        // Note that different ID can have same VID,
        //   because VID is unique in one organization but not across organizations.
        ID2VIDMap orgID2VID;
        // align: range of target vids: [off[vid], off[vid+1]) -> [,) isLocatedIn ...
        RangeIndex cntyCompany, cityUniv;
        // orgMap: { name -> OrgVid }
        Name2VIDMap orgMap;

        Vertex tagClass;
        VID tagClassNum = 0;
        ID2VIDMap tagClassID2VID;
        // subClassMap: TagClass VID -> subTagClass in VIDVec
        subClassMap subTagClassMap;
        // tagClassMap: { name -> TagClassVid }
        Name2VIDMap tagClassMap;

        Vertex tag;
        VID tagNum = 0;
        ID2VIDMap tagID2VID;
        /* classHasTag(align):
         * { offset: range of tag vids:[off[vid], off[vid+1]) }
         * Note: if a tagClass has no tag, then
         *   the offset will be same as the previous one.
         * hasType: TagId | TagClassId
         * Tag (0..*)--hasType-->(1) TagClass
         */
        RangeIndex tagClassTag;
        /* tagClassTagNaive(align):
         * { offset: range of tag vids:[off[vid], off[vid+1])
         *   value: tagId }
         * Note: if a tagClass has no tag, then
         *   the offset will be same as the previous one.
         * hasType: TagId | TagClassId
         * Tag (0..*)--hasType-->(1) TagClass
         */
        EdgePack tagClassTagNaive;
        // tagMap: { name -> TagVid }
        Name2VIDMap tagMap;

        Language language;
        Str2VIDMap languageMap;

        Person person;
        VID personNum = 0;
        ID2VIDMap personID2VID;
        /* cityPerson(align):
         * { offset: range of person vids:[off[vid], off[vid+1]) }
         * Note: If no person is located in a city, then
         *   the offset will be same as the previous one.
         * isLocatedIn: creationDate | PersonId | CityId
         * Person (0..*)--isLocatedIn-->(1) City
         */
        RangeIndex cityPerson;
        /* cityPersonNaive(align):
         * { offset: range of person vids:[off[vid], off[vid+1])
         *   value: personId }
         * Note: If no person is located in a city, then
         *   the offset will be same as the previous one.
         * isLocatedIn: creationDate | PersonId | CityId
         * Person (0..*)--isLocatedIn-->(1) City
         */
        EdgePack cityPersonNaive;
        /* knows(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: personId, creationDate }
         * Note: The offset maybe same as the previous one if no knows edge.
         *       Two knows for larger and smaller person vids.
         * knows: creationDate | Person1Id | Person2Id
         * Person (0..*)--knows-->(0..*) Person
         */
        EdgeDatePack knowsLg, knowsSm;
        /* interestBy(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: PersonVid }
         * Note: If no person has interest in a tag, then
         *   the offset will be same as the previous one.
         * hasInterest: creationDate | personId | interestId
         * Person (0..*)--hasInterest-->(1..*) Tag
         */
        EdgePack interestBy;
        /* univStudents(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: StudentVid,
         *   valueUint: classYear, uint32_t }
         * Note: If an university has no student, then
         *   the offset will be same as the previous one.
         *   Acutally, its percentage is high(~80%),
         *   but its total number is 1304(relatively small).
         * studyAt: creationDate | PersonId | UniversityId | classYear
         * Person (0..*)--studyAt-->(0..*) University
         */
        EdgeUintPack univStudents;
        /* compWorkers(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: PersonVid }
         * Note: If a company has no worker, then
         *   the offset will be same as the previous one.
         * workAt: creationDate | PersonId | CompanyId | workFrom
         * Person (0..*)--workAt-->(0..*) Company
         */
        EdgePack compWorkers;

        Forum forum;
        VID forumNum = 0;
        ID2VIDMap forumID2VID;
        /* perModForum(align):
         * { offset: range of forum vids:[off[vid], off[vid+1]) }
         * Note: If a forums has no moderator, then
         *   the offset will be same as the previous one.
         * hasModerator: creationDate | ForumId | PersonId
         * Forum (0..*)--hasModerator-->(0..1) Person
         */
        RangeIndex perModForum;
        /* perModForumNaive(align):
         * { offset: range of forum vids:[off[vid], off[vid+1])
         *   value: ForumVid }
         */
        EdgePack perModForumNaive;
        /* containOfPost(align):
         * { offset: range of post vids:[off[vid], off[vid+1]) }
         * Note: If a forum has no post, then
         *   the offset will be same as the previous one.
         * containerOf: creationDate | ForumId | PostId
         * Forum (1)--containerOf-->(0..*) Post
         */
        RangeIndex forumPost;
        /* containOfPostNaive(align):
         * { offset: range of post vids:[off[vid], off[vid+1])
         *   value: PostVid }
         */
        EdgePack forumPostNaive;
        /* forumPerson(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: personVId, creationDate }
         * Note: If a forum has no member, then
         *   the offset will be same as the previous one.
         * hasMember: creationDate | ForumId | PersonId
         * Forum (0..*)--hasMember-->(1..*) Person
         */
        EdgeDatePack forumPerson;
        /* taggedForum(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: ForumVid }
         * Note: If a tag has no forum, then
         *   the offset will be same as the previous one.
         * hasTag: creationDate | ForumId | TagId
         * Forum (0..*)--hasTag-->(1..*) Tag
         */
        EdgePack taggedForum;

        Post post;
        VID postNum = 0;
        ID2VIDMap postID2VID;
        // uint32_t maxPostCmtNum = 0;
        // uint32_t maxPersonPostNum = 0;
        // uint32_t maxLikesPostNum = 0;
        // uint32_t maxPostLikersNum = 0;
        uint32_t maxPostTagNum = 0;
        uint32_t maxtaggedPostNum = 0;
        // uint32_t maxCntyPostNum = 0;
        /* belongToForum(align)
         * { forumVid }
         * containerOf: creationDate | ForumId | PostId
         * Forum (1)--containerOf-->(0..*) Post
         */
        VIDVec postForum;
        /* hasReply(map):
         * { map: vid -> idx of offset(target vid of comments and sub-comments),
         *   offset: range[off[idx], off[idx+1]),
         *   num: num of direct comment reply of post
         *     -> direct range[off[idx], off[idx]+num[idx]) }
         * Note: If a message has no comment, then the map is empty. And
         *       it contains both comments and sub-comments.
         * replyOf:
         *          creationDate | CommentId | PostId
         *          creationDate | Comment1Id | Comment2Id
         * Comment (0..*)--replyOf-->(1) Message
         */
        RangeNumMap postCmt;
        /* personCreateMsg(align):
         * { offset: [off[idx], off[idx+1]),
         *   value: vid of msgs }
         * Note: If a person has no post, then
         *   the offset will be same as the previous one.
         * hasCreator: creationDate | PostId | PersonId
         * Post (0..*)--hasCreator-->(1) Person
         */
        EdgePack personPost;
        /* postCreator(align):
         * { personVid }
         * Post (0..*)--hasCreator-->(1) Person
         */
        VIDVec postCreator;
        /* likes(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: PostVid, creationDate }
         * Note: The offset maybe same as the previous one if no likes edge
         * likes: creationDate | PersonId | PostId
         * Person (0..*)--likes-->(0..*) Msg
         */
        EdgeDatePack likesPost;
        /* likers(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: PersonVid, creationDate }
         * Note: If a post has no liker, then
         *   the offset will be same as the previous one.
         * likes: creationDate | PersonId | PostId
         * Person (0..*)--likes-->(0..*) Msg
         */
        EdgeDatePack postLikers;
        /* msgHasTag(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: TagVid }
         * Note: The offset maybe same as the previous one if no hasTag edge
         * hasTag: creationDate | MsgId | TagId
         * Msg (0..*)--hasTag-->(0..*) Tag
         */
        EdgePack postTag;
        // /* msgHasTag(map):
        //  * { map: vid -> idx of offset(target vid of tags),
        //  *   offset: range[off[idx], off[idx+1]),
        //  *   value: TagVid }
        //  * Note: If a message has no tag, then the map is empty.
        //  * hasTag: creationDate | MsgId | TagId
        //  * Msg (0..*)--hasTag-->(0..*) Tag
        //  */
        // EdgeMap postTag; // worse
        /* taggedPost(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: PostVid }
         * Note: If a tag has no post, then
         *   the offset will be same as the previous one.
         * hasTag: creationDate | MsgId | TagId
         * Msg (0..*)--hasTag-->(1..*) Tag
         */
        EdgePack taggedPost;
        /* cntyPost(align):
         * { offset: range[off[vid], off[vid+1]),
         *   value: PostVid }
         * Note: If a country has no post, then
         *   the offset will be same as the previous one.
         * isLocatedIn: creationDate | PostId | CountryId
         * Post (0..*)--isLocatedIn-->(1) Country
         */
        EdgePack cntyPost;

        Comment comment;
        VID commentNum = 0;
        ID2VIDMap commentID2VID;
        // uint32_t maxCmtSubCmtNum = 0;
        // uint32_t maxPersonCmtNum = 0;
        // uint32_t maxLikesCmtNum = 0;
        // uint32_t maxCmtLikersNum = 0;
        uint32_t maxCmtTagNum = 0;
        uint32_t maxtaggedCmtNum = 0;
        // uint32_t maxCntyCmtNum = 0;
        /* belongToForum(align)
         * { ForumVid }
         * containerOf: creationDate | ForumId | PostId
         * Forum (1)--containerOf-->(0..*) Post
         * replyOf: creationDate | Comment1Id | Comment2Id
         * Comment (0..*)--replyOf-->(1) Message
         */
        VIDVec cmtForum;
        // // Just for counting the number of sub-comments
        // // What we can todo is:
        // //  1. change the EdgeMap to a vector of num;
        // //  2. record the vid of sub-comments and pack it as EdgeMap;
        // //  3. keep the map(or 1.) and add the comments as BFS.
        // std::unordered_map<VID, uint32_t> cmtSubCmtNum; // BI5
        /* hasReply(map):
         * { map: vid -> idx of offset(target vid of sub-comments),
         *   offset: range[off[idx+1], off[idx+1]+num[idx]),
         *   num: num of direct sub-comment reply of comment }
         * Note: if a comment has no sub-comment, then the map is empty.
         *       With leading zero in offset, it means off[idx+1] is the start
         *       of the range, and off[idx+1]+num[idx] is the end.
         *       We can use the RangeNumMap like postCmt because we store comments
         *       and sub-comments as BFS(in the same comment array), so we can
         *       find the range of sub-comments().
         *       We need num because all comments(including posts') are stored in the same array.
         * replyOf: creationDate | Comment1Id | Comment2Id
         * Comment (0..*)--replyOf-->(1) Message
         */
        RangeNumMap cmtSubCmt;
        // personCreateMsg(align): { offset, value }
        EdgePack personCmt;
        // cmtCreator(align): { personVid }
        VIDVec cmtCreator;
        // likes(align): { offset, value, creationDate }
        EdgeDatePack likesCmt;
        // likers(align): { offset, value, creationDate }
        EdgeDatePack cmtLikers;
        // msgHasTag(align): { offset, value }
        EdgePack cmtTag;
        // taggedCmt(align): { offset, value }
        EdgePack taggedCmt;
        // cntyCmt(align): { offset, value }
        EdgePack cntyCmt;

        // Constructor
        Graph()
        {
        }

        // Function to count the number of nodes and edges in the graph
        void countNum()
        {
            continentNum = continent.id.size();
            countryNum = country.id.size();
            cityNum = city.id.size();
            companyNum = company.id.size();
            univNum = university.id.size();
            tagClassNum = tagClass.id.size();
            tagNum = tag.id.size();
            personNum = person.id.size();
            forumNum = forum.id.size();
            postNum = post.id.size();
            commentNum = comment.id.size();
        }

        void writeRangeMemoryReport(const std::string &output_dir) const
        {
            namespace fs = std::filesystem;
            fs::path dir = output_dir.empty() ? fs::path("results") : fs::path(output_dir);
            fs::create_directories(dir);
            fs::path out_path = dir / "range_memory.csv";

            std::ofstream out(out_path);
            if (!out)
            {
                std::cerr << "Failed to open range memory report: " << out_path << "\n";
                return;
            }

            // Use vector sizes (not capacity) to keep results consistent across CSV build vs. binary load.
            out << "name,range_bytes,naive_bytes,extra_bytes,naive_over_range,range_offsets,naive_offsets,naive_values\n";

            size_t total_range = 0;
            size_t total_naive = 0;
            auto write_row = [&](const char *name, const RangeIndex &range, const EdgePack &naive)
            {
                size_t range_bytes = bytesForRangeIndex(range);
                size_t naive_bytes = bytesForEdgePack(naive);
                long long extra_bytes = static_cast<long long>(naive_bytes) - static_cast<long long>(range_bytes);
                double ratio = range_bytes > 0 ? static_cast<double>(naive_bytes) / range_bytes : 0.0;

                out << name << "," << range_bytes << "," << naive_bytes << "," << extra_bytes << "," << ratio << ","
                    << range.offset.size() << "," << naive.offset.size() << "," << naive.value.size() << "\n";

                total_range += range_bytes;
                total_naive += naive_bytes;
            };

            write_row("isPartOf", cntyCity, cntyCityNaive);
            write_row("isLocatedIn", cityPerson, cityPersonNaive);
            write_row("hasType", tagClassTag, tagClassTagNaive);
            write_row("hasModerator", perModForum, perModForumNaive);
            write_row("containerOf", forumPost, forumPostNaive);

            long long total_extra = static_cast<long long>(total_naive) - static_cast<long long>(total_range);
            double total_ratio = total_range > 0 ? static_cast<double>(total_naive) / total_range : 0.0;
            out << "total," << total_range << "," << total_naive << "," << total_extra << "," << total_ratio << ",,,\n";
        }

        // Function to load Place and isPartOf edges to the graph
        void loadPlace(PlaceMap &place_map, isPartOfMap &isPartOf_map, IDVec &continent_id)
        {
            // sort continent_id
            std::sort(continent_id.begin(), continent_id.end());
            // Add continent to the graph
            for (const auto &cont : continent_id)
            {
                addPlace(continent, cont, place_map[cont]);
                // Add country to the graph
                for (auto &cnty : isPartOf_map[cont])
                {
                    addPlace(country, cnty, place_map[cnty]);
                    // Add city to the graph
                    for (auto &cty : isPartOf_map[cnty])
                    {
                        addPlace(city, cty, place_map[cty]);
                    }
                    cntyCity.addValue(city.id.size());
                    // cntyCityNaive
                    IDVec cityIds;
                    VIDVec cityVids;
                    if (getHashMapValue(isPartOf_map, cnty, cityIds))
                    {
                        for (auto &cityId : cityIds)
                        {
                            cityVids.emplace_back(placeID2VID[cityId]);
                        }
                    }
                    cntyCityNaive.addValue(cityVids);
                }
                contCountry.addValue(country.id.size());
            }
            continentNum = continent.id.size();
            countryNum = country.id.size();
            cityNum = city.id.size();
        }

        void applyCompressionPlan(
            const CompressionPlan &plan,
            const PlaceMap &place_map,
            const OrgMap &org_map,
            const PersonMap &person_map)
        {
            auto apply_place_plan = [&](const CompressionLabel label, Place &place)
            {
                const auto *vertex_plan = plan.findVertexPlan(label);
                if (vertex_plan == nullptr)
                {
                    return;
                }
                for (const auto id : vertex_plan->ordered_ids)
                {
                    auto it = place_map.find(id);
                    if (it == place_map.end())
                    {
                        throw std::runtime_error("Missing place vertex in compression plan application.");
                    }
                    addPlace(place, id, it->second);
                }
            };

            auto apply_org_plan = [&](const CompressionLabel label, Vertex &org)
            {
                const auto *vertex_plan = plan.findVertexPlan(label);
                if (vertex_plan == nullptr)
                {
                    return;
                }
                for (const auto id : vertex_plan->ordered_ids)
                {
                    auto it = org_map.find(id);
                    if (it == org_map.end())
                    {
                        throw std::runtime_error("Missing organisation vertex in compression plan application.");
                    }
                    addOrg(org, id, it->second);
                }
            };

            auto apply_person_plan = [&]()
            {
                const auto *vertex_plan = plan.findVertexPlan(CompressionLabel::Person);
                if (vertex_plan == nullptr)
                {
                    return;
                }
                for (const auto id : vertex_plan->ordered_ids)
                {
                    auto it = person_map.find(id);
                    if (it == person_map.end())
                    {
                        throw std::runtime_error("Missing person vertex in compression plan application.");
                    }
                    addPerson(id, it->second);
                }
            };

            auto apply_relation_plan = [&](const char *name, RangeIndex &range, EdgePack *fallback)
            {
                const auto *relation_plan = plan.findRelationPlan(name);
                if (relation_plan == nullptr)
                {
                    return;
                }
                if (relation_plan->has_range_index)
                {
                    range = relation_plan->range_index;
                }
                if (fallback != nullptr && relation_plan->has_fallback_edges)
                {
                    *fallback = relation_plan->fallback_edges;
                }
            };

            resetPlaceOrgPersonSegment();

            apply_place_plan(CompressionLabel::Continent, continent);
            apply_place_plan(CompressionLabel::Country, country);
            apply_place_plan(CompressionLabel::City, city);
            continentNum = continent.id.size();
            countryNum = country.id.size();
            cityNum = city.id.size();

            apply_org_plan(CompressionLabel::Company, company);
            apply_org_plan(CompressionLabel::University, university);
            companyNum = company.id.size();
            univNum = university.id.size();

            apply_person_plan();
            personNum = person.id.size();

            apply_relation_plan("ContinentCountry", contCountry, nullptr);
            apply_relation_plan("CountryCity", cntyCity, &cntyCityNaive);
            apply_relation_plan("CountryCompany", cntyCompany, nullptr);
            apply_relation_plan("CityUniversity", cityUniv, nullptr);
            apply_relation_plan("CityPerson", cityPerson, &cityPersonNaive);
        }

        void applyTagCompressionPlan(
            const CompressionPlan &plan,
            const TagMap &tag_map)
        {
            const auto *tag_class_plan = plan.findVertexPlan(CompressionLabel::TagClass);
            if (tag_class_plan != nullptr && tag_class_plan->ordered_ids != tagClass.id)
            {
                throw std::runtime_error("Existing TagClass order does not match compression plan root order.");
            }

            resetTagSegment();

            const auto *tag_plan = plan.findVertexPlan(CompressionLabel::Tag);
            if (tag_plan != nullptr)
            {
                for (const auto id : tag_plan->ordered_ids)
                {
                    auto it = tag_map.find(id);
                    if (it == tag_map.end())
                    {
                        throw std::runtime_error("Missing tag vertex in compression plan application.");
                    }
                    addTag(id, it->second);
                }
            }
            tagNum = tag.id.size();

            const auto *relation_plan = plan.findRelationPlan("TagClassTag");
            if (relation_plan != nullptr)
            {
                if (relation_plan->has_range_index)
                {
                    tagClassTag = relation_plan->range_index;
                }
                if (relation_plan->has_fallback_edges)
                {
                    tagClassTagNaive = relation_plan->fallback_edges;
                }
            }
        }

        void applyForumPostCompressionPlan(
            const CompressionPlan &plan,
            const ForumMap &forum_map,
            const PostMap &post_map)
        {
            auto apply_forum_plan = [&]()
            {
                const auto *forum_plan = plan.findVertexPlan(CompressionLabel::Forum);
                if (forum_plan == nullptr)
                {
                    return;
                }
                for (const auto id : forum_plan->ordered_ids)
                {
                    auto it = forum_map.find(id);
                    if (it == forum_map.end())
                    {
                        throw std::runtime_error("Missing forum vertex in compression plan application.");
                    }
                    addForum(id, it->second);
                }
            };

            auto apply_post_plan = [&]()
            {
                const auto *post_plan = plan.findVertexPlan(CompressionLabel::Post);
                if (post_plan == nullptr)
                {
                    return;
                }
                for (const auto id : post_plan->ordered_ids)
                {
                    auto it = post_map.find(id);
                    if (it == post_map.end())
                    {
                        throw std::runtime_error("Missing post vertex in compression plan application.");
                    }
                    addPost(id, it->second);
                }
            };

            auto apply_relation_plan = [&](const char *name, RangeIndex &range, EdgePack &fallback)
            {
                const auto *relation_plan = plan.findRelationPlan(name);
                if (relation_plan == nullptr)
                {
                    return;
                }
                if (relation_plan->has_range_index)
                {
                    range = relation_plan->range_index;
                }
                if (relation_plan->has_fallback_edges)
                {
                    fallback = relation_plan->fallback_edges;
                }
            };

            resetForumPostSegment();
            apply_forum_plan();
            forumNum = forum.id.size();
            apply_post_plan();
            postNum = post.id.size();

            apply_relation_plan("PersonForum", perModForum, perModForumNaive);
            apply_relation_plan("ForumPost", forumPost, forumPostNaive);

            postForum.resize(post.id.size());
            for (VID forum_vid = 0; forum_vid < forum.id.size(); ++forum_vid)
            {
                VID start = forumPostNaive.offset[forum_vid];
                VID end = forumPostNaive.offset[forum_vid + 1];
                for (VID idx = start; idx < end; ++idx)
                {
                    postForum[forumPostNaive.value[idx]] = forum_vid;
                }
            }
        }

        void applyCommentCompressionPlan(
            const CommentCompressionPlan &plan,
            const CommentMap &comment_map)
        {
            resetCommentSegment();
            for (const auto id : plan.ordered_comment_ids)
            {
                auto it = comment_map.find(id);
                if (it == comment_map.end())
                {
                    throw std::runtime_error("Missing comment vertex in compression plan application.");
                }
                addComment(id, it->second);
            }
            commentNum = comment.id.size();
            cmtForum = plan.comment_forum;
            postCmt = plan.post_comment;
            cmtSubCmt = plan.comment_sub_comment;
        }

        void applyHasInterestCompressionPlan(const InterestCompressionPlan &plan)
        {
            interestBy = plan.interest_by;
        }

        void applyStudyAtCompressionPlan(const StudyAtCompressionPlan &plan)
        {
            univStudents = plan.univ_students;
        }

        void applyWorkAtCompressionPlan(const WorkAtCompressionPlan &plan)
        {
            compWorkers = plan.comp_workers;
        }

        void applyForumMemberCompressionPlan(const ForumMemberCompressionPlan &plan)
        {
            forumPerson = plan.forum_person;
        }

        void applyForumTagCompressionPlan(const ForumTagCompressionPlan &plan)
        {
            taggedForum = plan.tagged_forum;
        }

        void applyPostCreatorCompressionPlan(const MessageCreatorCompressionPlan &plan)
        {
            personPost = plan.person_msg;
            postCreator = plan.msg_creator;
        }

        void applyCommentCreatorCompressionPlan(const MessageCreatorCompressionPlan &plan)
        {
            personCmt = plan.person_msg;
            cmtCreator = plan.msg_creator;
        }

        void applyPostTagCompressionPlan(const MessageTagCompressionPlan &plan)
        {
            postTag = plan.msg_tag;
            taggedPost = plan.tagged_msg;
            maxPostTagNum = plan.max_msg_tag_num;
            maxtaggedPostNum = plan.max_tagged_msg_num;
        }

        void applyCommentTagCompressionPlan(const MessageTagCompressionPlan &plan)
        {
            cmtTag = plan.msg_tag;
            taggedCmt = plan.tagged_msg;
            maxCmtTagNum = plan.max_msg_tag_num;
            maxtaggedCmtNum = plan.max_tagged_msg_num;
        }

        void applyPostLikesCompressionPlan(const MessageLikesCompressionPlan &plan)
        {
            likesPost = plan.likes_msg;
            postLikers = plan.msg_likers;
        }

        void applyCommentLikesCompressionPlan(const MessageLikesCompressionPlan &plan)
        {
            likesCmt = plan.likes_msg;
            cmtLikers = plan.msg_likers;
        }

        void applyPostLocationCompressionPlan(const MessageLocationCompressionPlan &plan)
        {
            cntyPost = plan.country_msg;
        }

        void applyCommentLocationCompressionPlan(const MessageLocationCompressionPlan &plan)
        {
            cntyCmt = plan.country_msg;
        }

        // Function to load Organsation and isLocatedIn edges to the graph
        void loadOrg(OrgMap &org_map, orgLocatedInMap &isLocatedIn_map)
        {
            uint32_t count_key = 0;
            for (const auto &cntyId : country.id)
            {
                IDVec orgVec;
                if (getHashMapValue(isLocatedIn_map, cntyId, orgVec))
                {
                    for (auto &orgId : orgVec)
                    {
                        addOrg(company, orgId, org_map[orgId]);
                    }
                    count_key++;
                }
                cntyCompany.addValue(company.id.size());
            }
            companyNum = company.id.size();

            // printf("[Organisation_isLocatedIn_Place](Company) map: key.size = %lu, align: countryNum = %lu -> map/align = %.2f\n",
            //        count_key, countryNum, (double)count_key / (countryNum));
            // printf("[Organisation_isLocatedIn_Place](University) map: key.size = %lu, align: cityNum = %lu -> map/align = %.2f\n",
            //        isLocatedIn_map.size() - count_key, cityNum, (double)(isLocatedIn_map.size() - count_key) / cityNum);

            for (const auto &cityId : city.id)
            {
                IDVec orgVec;
                if (getHashMapValue(isLocatedIn_map, cityId, orgVec))
                {
                    for (auto &orgId : orgVec)
                    {
                        addOrg(university, orgId, org_map[orgId]);
                    }
                }
                cityUniv.addValue(university.id.size());
            }
            univNum = university.id.size();
        }

        // Function to load TagClass and isSubclassOf edges to the graph
        void loadTagClass(TagClassMap &tagClass_map, isSubclassOfMap &isSubclassOf_map)
        {
            for (const auto &tagClassEnt : tagClass_map)
            {
                addTagClass(tagClassEnt.first, tagClassEnt.second);
            }
            tagClassNum = tagClass.id.size();
            // Add subTagClass to the graph
            for (VID tagClassVID = 0; tagClassVID < tagClassNum; ++tagClassVID)
            {
                const auto &tagClassId = tagClass.id[tagClassVID];
                IDVec subTagClassVec;
                if (getHashMapValue(isSubclassOf_map, tagClassId, subTagClassVec))
                {
                    // VID tagClassVID = tagClassID2VID[tagClassId];
                    for (auto &subTagClass : subTagClassVec)
                    {
                        VID subClassVID = tagClassID2VID[subTagClass];
                        subTagClassMap[tagClassVID].emplace_back(subClassVID);
                    }
                }
            }
        }

        // Function to load Tag and hasType edges to the graph
        void loadTag(TagMap &tag_map, hasTypeMap &hasType_map)
        {
            for (auto vid = 0; vid < tagClassNum; ++vid)
            {
                const auto &tClass = tagClass.id[vid];
                IDVec tagVec;
                if (getHashMapValue(hasType_map, tClass, tagVec))
                {
                    for (auto &tagId : tagVec)
                    {
                        addTag(tagId, tag_map[tagId]);
                    }
                }
                tagClassTag.addValue(tag.id.size());
            }
            // tagClassTagNaive
            for (auto vid = 0; vid < tagClassNum; ++vid)
            {
                const auto &tClassId = tagClass.id[vid];
                VIDVec tagVids;
                IDVec tagVec;
                if (getHashMapValue(hasType_map, tClassId, tagVec))
                {
                    for (auto &tagId : tagVec)
                    {
                        auto tagVID = tagID2VID[tagId];
                        tagVids.emplace_back(tagVID);
                    }
                }
                tagClassTagNaive.addValue(tagVids);
            }
            tagNum = tag.id.size();
        }

        // Function to load Person and isLocatedIn edges to the graph
        void loadPerson(PersonMap &person_map, isLocatedInMap &isLocatedIn_map)
        {
            for (VID vid = 0; vid < cityNum; ++vid)
            {
                const auto &city_id = city.id[vid];
                isLocatedInAttr ctyPerAttr;
                // cityPersonNaive
                VIDVec personVids;
                if (getHashMapValue(isLocatedIn_map, city_id, ctyPerAttr))
                {
                    for (auto i = 0; i < ctyPerAttr.PersonId.size(); i++)
                    {
                        auto personId = ctyPerAttr.PersonId[i];
                        addPerson(personId, person_map[personId]);
                        personVids.emplace_back(personID2VID[personId]);
                    }
                    // cityPerson.addMap(vid, person.id.size());
                }
                cityPerson.addValue(person.id.size());
                cityPersonNaive.addValue(personVids);
            }
            personNum = person.id.size();
        }

        // Function to load knows edges to the graph
        void loadKnows(knowsMap &knows_map)
        {
            for (const auto &person : person.id)
            {
                knowsAttr perKnowsAttr;
                getHashMapValue(knows_map, person, perKnowsAttr);
                auto perVID = personID2VID[person];
                VIDVec lgVids, smVids;
                DateTimeVec lgDates, smDates;
                // combine the two fields into one vector
                struct knowsVidDate
                {
                    VID vid;
                    DateTime date;
                };
                auto cmp = [](const knowsVidDate &a, const knowsVidDate &b)
                { return a.vid < b.vid; };
                std::vector<knowsVidDate> lgKnows, smKnows;
                for (auto i = 0; i < perKnowsAttr.PersonId.size(); i++)
                {
                    auto per2Id = perKnowsAttr.PersonId[i];
                    auto creationDate = perKnowsAttr.creationDate[i];
                    auto per2VID = personID2VID[per2Id];
                    if (perVID < per2VID)
                    {
                        // lgVids.emplace_back(per2VID);
                        // lgDates.emplace_back(creationDate);
                        lgKnows.emplace_back(knowsVidDate{per2VID, creationDate});
                    }
                    else if (perVID > per2VID)
                    {
                        // smVids.emplace_back(per2VID);
                        // smDates.emplace_back(creationDate);
                        smKnows.emplace_back(knowsVidDate{per2VID, creationDate});
                    }
                    else
                    {
                        // Self-loop, ignore it.
                    }
                }
                // sort before add to the graph
                std::sort(lgKnows.begin(), lgKnows.end(), cmp);
                std::sort(smKnows.begin(), smKnows.end(), cmp);
                for (auto &knows : lgKnows)
                {
                    lgVids.emplace_back(knows.vid);
                    lgDates.emplace_back(knows.date);
                }
                for (auto &knows : smKnows)
                {
                    smVids.emplace_back(knows.vid);
                    smDates.emplace_back(knows.date);
                }
                knowsLg.addValue(lgVids, lgDates);
                knowsSm.addValue(smVids, smDates);
            }
        }

        // Function to load Person_hasInterest_Tag edge to the graph
        void loadHasInterest(hasInterestMap &hasInterest_map)
        {
            for (VID vid = 0; vid < tagNum; ++vid)
            {
                const auto &tagId = tag.id[vid];
                hasInterestAttr perTagAttr;
                VIDVec perVids;
                if (getHashMapValue(hasInterest_map, tagId, perTagAttr))
                {
                    for (auto i = 0; i < perTagAttr.PersonId.size(); i++)
                    {
                        auto perId = perTagAttr.PersonId[i];
                        perVids.emplace_back(personID2VID[perId]);
                    }
                }
                interestBy.addValue(perVids);
            }
        }

        // Add Person_likes_Msg edge to the graph
        void addLikesMsg(EdgeDatePack &likesMsg, likesMap &likes_map, ID2VIDMap &msgID2VID)
        {
            for (const auto &person : person.id)
            {
                likesAttr perLikesAttr;
                getHashMapValue(likes_map, person, perLikesAttr);
                auto perVID = personID2VID[person];
                VIDVec msgVids;
                DateTimeVec msgDates;
                for (auto i = 0; i < perLikesAttr.MsgId.size(); i++)
                {
                    auto msgId = perLikesAttr.MsgId[i];
                    auto creationDate = perLikesAttr.creationDate[i];
                    msgVids.emplace_back(msgID2VID[msgId]);
                    msgDates.emplace_back(creationDate);
                }
                likesMsg.addValue(msgVids, msgDates);
            }
        }

        // Add Msg_hasLikers_Person(Person_likes_Msg) edge to the graph
        void addMsgLikers(EdgeDatePack &msgLikers, likersMap &likers_map, Msg msg, ID2VIDMap &msgID2VID)
        {
            for (const auto &msgId : msg.id)
            {
                likersAttr msgLikersAttr;
                getHashMapValue(likers_map, msgId, msgLikersAttr);
                VIDVec perVids;
                DateTimeVec perDates;
                for (auto i = 0; i < msgLikersAttr.PersonId.size(); i++)
                {
                    auto perId = msgLikersAttr.PersonId[i];
                    auto creationDate = msgLikersAttr.creationDate[i];
                    perVids.emplace_back(personID2VID[perId]);
                    perDates.emplace_back(creationDate);
                }
                msgLikers.addValue(perVids, perDates);
            }
        }

        // Function to load Person_studyAt_University edge to the graph
        void loadStudyAt(univStuMap &univStu_map)
        {
            for (VID vid = 0; vid < univNum; ++vid)
            {
                const auto &univId = university.id[vid];
                univStuAttr perUnivAttr;
                VIDVec perVids;
                std::vector<uint32_t> stuYears;
                if (getHashMapValue(univStu_map, univId, perUnivAttr))
                {
                    for (auto i = 0; i < perUnivAttr.PersonId.size(); i++)
                    {
                        auto perId = perUnivAttr.PersonId[i];
                        perVids.emplace_back(personID2VID[perId]);
                        stuYears.emplace_back(perUnivAttr.classYear[i]);
                    }
                }
                univStudents.addValue(perVids, stuYears);
            }
        }

        // Function to load Person_workAt_Company edge to the graph
        void loadWorkAt(compWorkerMap &compWorker_map)
        {
            for (VID vid = 0; vid < companyNum; ++vid)
            {
                const auto &compId = company.id[vid];
                compWorkerAttr perCompAttr;
                VIDVec perVids;
                if (getHashMapValue(compWorker_map, compId, perCompAttr))
                {
                    for (auto i = 0; i < perCompAttr.PersonId.size(); i++)
                    {
                        auto perId = perCompAttr.PersonId[i];
                        perVids.emplace_back(personID2VID[perId]);
                    }
                }
                compWorkers.addValue(perVids);
            }
        }

        // Function to load Forum and hasModerator edges to the graph
        void loadForum(ForumMap &forum_map, hasModeratorMap &hasModerator_map)
        {
            for (VID vid = 0; vid < personNum; ++vid)
            {
                const auto &perId = person.id[vid];
                hasModeratorAttr perForumAttr;
                // perModForumNaive
                VIDVec forumVids;
                if (getHashMapValue(hasModerator_map, perId, perForumAttr))
                {
                    for (auto i = 0; i < perForumAttr.ForumId.size(); i++)
                    {
                        auto forumId = perForumAttr.ForumId[i];
                        auto creationDate = perForumAttr.creationDate[i];
                        addForum(forumId, forum_map[forumId]);
                        // remove visited forums from forum_map
                        forum_map.erase(forumId);
                        // Naive
                        forumVids.emplace_back(forumID2VID[forumId]);
                    }
                    // perModForum.addMap(personID2VID[perId], forum.id.size());
                }
                perModForum.addValue(forum.id.size());
                perModForumNaive.addValue(forumVids);
            }
            // If there are forums left in forum_map, they have no moderator
            for (const auto &forum : forum_map)
            {
                addForum(forum.first, forum.second);
            }
            forumNum = forum.id.size();
        }

        // Function to load Forum_hasMember_Person edge to the graph
        void loadHasMember(hasMemberMap &hasMember_map)
        {
            for (const auto &forum : forum.id)
            {
                hasMemberAttr forumPerAttr;
                VIDVec perVids;
                DateVec perDates;
                getHashMapValue(hasMember_map, forum, forumPerAttr);
                for (auto i = 0; i < forumPerAttr.PersonId.size(); i++)
                {
                    auto personId = forumPerAttr.PersonId[i];
                    auto creationDate = forumPerAttr.creationDate[i];
                    VID perVID = personID2VID[personId];
                    perVids.push_back(perVID);
                    perDates.push_back(creationDate);
                }
                forumPerson.addValue(perVids, perDates);
            }
        }

        // Function to load Forum_hasTag_Tag edge to the graph
        void loadForumTag(taggedForumMap &taggedForum_map)
        {
            for (VID vid = 0; vid < tagNum; ++vid)
            {
                const auto &tagId = tag.id[vid];
                taggedForumAttr forumTagAttr;
                VIDVec forumVids;
                if (getHashMapValue(taggedForum_map, tagId, forumTagAttr))
                {
                    for (auto i = 0; i < forumTagAttr.ForumId.size(); i++)
                    {
                        auto forumId = forumTagAttr.ForumId[i];
                        forumVids.emplace_back(forumID2VID[forumId]);
                    }
                }
                taggedForum.addValue(forumVids);
            }
        }

        // Function to load Post and containerOf edges to the graph
        void loadPost(PostMap &post_map, containerOfMap &containerOf_map)
        {
            for (VID vid = 0; vid < forumNum; ++vid)
            {
                const auto &forumId = forum.id[vid];
                containerOfAttr forumPostAttr;
                // forumPostNaive
                VIDVec postVids;
                if (getHashMapValue(containerOf_map, forumId, forumPostAttr))
                {
                    for (auto i = 0; i < forumPostAttr.PostId.size(); i++)
                    {
                        auto postId = forumPostAttr.PostId[i];
                        auto creationDate = forumPostAttr.creationDate[i];
                        addPost(postId, post_map[postId]);
                        postForum.emplace_back(forumID2VID[forumId]);
                        postVids.emplace_back(postID2VID[postId]);
                    }
                    // forumPost.addMap(forumID2VID[forumId], post.id.size());
                }
                forumPost.addValue(post.id.size());
                forumPostNaive.addValue(postVids);
            }
            postNum = post.id.size();
        }

        // Add Msg_hasCreator_Person edge to the graph
        void addMsgHasCreator(createMap &create_map, VIDVec &msgCreator, EdgePack &personMsg, ID2VIDMap &msgID2VID)
        {
            for (VID perVID = 0; perVID < personNum; ++perVID)
            {
                const auto &perId = person.id[perVID];
                hasCreatorAttr perMsgAttr;
                VIDVec msgVIds;
                if (getHashMapValue(create_map, perId, perMsgAttr))
                {
                    for (auto i = 0; i < perMsgAttr.MsgId.size(); i++)
                    {
                        auto msgId = perMsgAttr.MsgId[i];
                        auto msgVID = msgID2VID[msgId];
                        msgVIds.emplace_back(msgVID);
                        msgCreator[msgVID] = perVID;
                    }
                    // personMsg.addMap(personID2VID[perId], msgVIds);
                }
                // sort before add to the graph
                std::sort(msgVIds.begin(), msgVIds.end());
                personMsg.addValue(msgVIds);
            }
        }

        // Function to load Post_hasCreator_Person edge to the graph
        void loadPostCreator(createMap &create_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[postHasCreator] map: key.size = %lu, align: personNum = %lu -> map/align = %.2f\n",
            //        create_map.size(), personNum, (double)create_map.size() / personNum);
            postCreator.resize(post.id.size());
            addMsgHasCreator(create_map, postCreator, personPost, postID2VID);
        }

        // Function to load Post hasTag edges to the graph
        void loadPostTag(msgHasTagMap &postHasTag_map, taggedMsgMap &taggedMsg_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[postHasTag] map: key.size = %lu, align: postNum = %lu -> map/align = %.2f\n",
            //        postHasTag_map.size(), postNum, (double)postHasTag_map.size() / postNum);
            addMsgHasTag(postTag, postHasTag_map, post, maxPostTagNum);
            addMsgHasTagInv(taggedPost, taggedMsg_map, postID2VID, maxtaggedPostNum);
        }

        // Function to load Person_likes_Post edge to the graph
        void loadLikesPost(likesMap &likesPost_map, likersMap &postLikers_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[likesPost] map: key.size = %lu, align: personNum = %lu -> map/align = %.2f\n",
            //        likesPost_map.size(), personNum, (double)likesPost_map.size() / personNum);
            // printf("[postLikers] map: key.size = %lu, align: postNum = %lu -> map/align = %.2f\n",
            //        postLikers_map.size(), postNum, (double)postLikers_map.size() / postNum);
            addLikesMsg(likesPost, likesPost_map, postID2VID);
            addMsgLikers(postLikers, postLikers_map, post, postID2VID);
        }

        // Function to load Post_isLocatedIn_Country edge to the graph
        void loadPostLocation(msgInCountryMap &postLocation_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[Post_isLocatedIn_Country] map: key.size = %lu, align: countryNum = %lu -> map/align = %.2f\n",
            //        postLocation_map.size(), countryNum, (double)postLocation_map.size() / countryNum);
            addMsgLocation(cntyPost, postLocation_map, postID2VID);
        }

        // Function to load Comment and replyOf edges to the graph
        void loadComment(CommentMap &comment_map, replyOfPostMap &replyOfPost_map, replyOfCommentMap &replyOfComment_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + num -> key.size + value.size*2
            // //   align: off(repeat + true) + num(repeat + true) -> repeat.size*2 + value.size*2
            // printf("[replyOfPost] map: key.size = %lu, align: postNum = %lu -> map/align = %.2f\n",
            //        replyOfPost_map.size(), postNum, (double)replyOfPost_map.size() / postNum);
            // printf("[replyOfComment] map: key.size = %lu, align: comment.size = %lu -> map/align = %.2f\n",
            //        replyOfComment_map.size(), comment_map.size(), (double)replyOfComment_map.size() / comment_map.size());
            size_t cmtCount = 0;
            // for (const auto &post : post.id)
            for (VID postVid = 0; postVid < postNum; ++postVid)
            {
                const auto &postId = post.id[postVid];
                replyOfAttr postCommentAttr;
                // post has comment and sub-comment
                if (getHashMapValue(replyOfPost_map, postId, postCommentAttr))
                {
                    // BFS
                    std::queue<ID> q;
                    // postCmtNum[postID2VID[post]] = postCommentAttr.CommentId.size();
                    cmtCount += postCommentAttr.CommentId.size();
                    // Initialize the queue with the given comment IDs and process them
                    for (const auto &cmtId : postCommentAttr.CommentId)
                    {
                        q.push(cmtId);
                    }
                    // Perform BFS to process both comments and sub-comments
                    while (!q.empty())
                    {
                        auto cmtId = q.front();
                        q.pop();
                        addComment(cmtId, comment_map[cmtId]);
                        cmtForum.emplace_back(postForum[postVid]);
                        // Add sub-comments to the queue
                        replyOfAttr subCmtAttr;
                        if (getHashMapValue(replyOfComment_map, cmtId, subCmtAttr))
                        {
                            // cmtSubCmtNum[commentID2VID[cmtId]] = subCmtAttr.CommentId.size();
                            // addSubCmt(cmtId, subCmtAttr.CommentId.size());
                            for (const auto &subCmtId : subCmtAttr.CommentId)
                            {
                                q.push(subCmtId);
                            }
                            cmtSubCmt.addMap(commentID2VID[cmtId], cmtCount, subCmtAttr.CommentId.size());
                            cmtCount += subCmtAttr.CommentId.size();
                        }
                    }
                    // Add post-comment edge to the graph
                    postCmt.addMap(postVid, comment.id.size(), postCommentAttr.CommentId.size());
                }
            }
            commentNum = comment.id.size();
        }

        // Function to load Comment_hasCreator_Person edge to the graph
        void loadCommentCreator(createMap &create_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[cmtHasCreator] map: key.size = %lu, align: personNum = %lu -> map/align = %.2f\n",
            //        create_map.size(), personNum, (double)create_map.size() / personNum);
            cmtCreator.resize(comment.id.size());
            addMsgHasCreator(create_map, cmtCreator, personCmt, commentID2VID);
        }

        // Function to load Comment hasTag edges to the graph
        void loadCommentTag(msgHasTagMap &commentHasTag_map, taggedMsgMap &taggedMsg_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[cmtHasTag] map: key.size = %lu, align: commentNum = %lu -> map/align = %.2f\n",
            //        commentHasTag_map.size(), commentNum, (double)commentHasTag_map.size() / commentNum);
            addMsgHasTag(cmtTag, commentHasTag_map, comment, maxCmtTagNum);
            addMsgHasTagInv(taggedCmt, taggedMsg_map, commentID2VID, maxtaggedCmtNum);
        }

        // Function to load Person_likes_Comment edge to the graph
        void loadLikesComment(likesMap &likesComment_map, likersMap &commentLikers_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[likesComment] map: key.size = %lu, align: personNum = %lu -> map/align = %.2f\n",
            //        likesComment_map.size(), personNum, (double)likesComment_map.size() / personNum);
            // printf("[commentLikers] map: key.size = %lu, align: commentNum = %lu -> map/align = %.2f\n",
            //        commentLikers_map.size(), commentNum, (double)commentLikers_map.size() / commentNum);
            addLikesMsg(likesCmt, likesComment_map, commentID2VID);
            addMsgLikers(cmtLikers, commentLikers_map, comment, commentID2VID);
        }

        // Function to load Comment_isLocatedIn_Country edge to the graph
        void loadCommentLocation(msgInCountryMap &commentLocation_map)
        {
            // // Analysis: map or align
            // //   map: key-idx + off + value -> key.size + off.size + value.size
            // //   align: off(repeat + true) + value -> (repeat.size + off.size) + value.size
            // printf("[Comment_isLocatedIn_Country] map: key.size = %lu, align: countryNum = %lu -> map/align = %.2f\n",
            //        commentLocation_map.size(), countryNum, (double)commentLocation_map.size() / countryNum);
            addMsgLocation(cntyCmt, commentLocation_map, commentID2VID);
        }

        // Serialize the current graph to a binary file
        void save(const std::string &path) const;

        // Load the graph from a binary file
        bool load(const std::string &path);

        friend class boost::serialization::access;

        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & continent;
            ar & country;
            ar & city;
            ar & placeID2VID;
            ar & placeMap;
            ar & cntyCity;
            ar & cntyCityNaive;
            ar & cityPerson;
            ar & cityPersonNaive;

            ar & company;
            ar & university;
            ar & orgMap;

            ar & tagClass;
            ar & tagClassMap;

            ar & tag;
            ar & tagMap;
            ar & tagClassTag;
            ar & tagClassTagNaive;

            ar & language;
            ar & languageMap;

            ar & person;
            ar & personID2VID;
            ar & knowsLg;
            ar & knowsSm;
            ar & interestBy;
            ar & univStudents;
            ar & compWorkers;

            ar & forum;
            // ar & forumID2VID;
            ar & perModForum;
            ar & perModForumNaive;
            ar & forumPost;
            ar & forumPostNaive;
            ar & forumPerson;
            // ar & taggedForum;

            ar & post;
            // ar & postID2VID;
            ar & postForum;
            ar & postCmt;
            ar & personPost;
            ar & postCreator;
            ar & likesPost;
            ar & postLikers;
            ar & postTag;
            ar & taggedPost;
            // ar & cntyPost;

            ar & comment;
            // ar & commentID2VID;
            ar & cmtForum;
            ar & cmtSubCmt;
            ar & personCmt;
            ar & cmtCreator;
            ar & likesCmt;
            ar & cmtLikers;
            ar & cmtTag;
            ar & taggedCmt;
            // ar & cntyCmt;
        }

        // Host-pinning state for CUDA async transfers
        bool hostPinned = false;
        std::vector<void *> pinnedPtrs;

        // Return whether host memory has been pinned
        bool isHostPinned() const { return hostPinned; }

        // Pin common contiguous host buffers for asynchronous GPU transfers
        bool pinHostMemory(const std::vector<std::string> &which = std::vector<std::string>())
        {
            if (hostPinned)
                return true;

            std::vector<std::pair<void *, size_t>> regs;
            auto try_add = [&](void *p, size_t bytes)
            {
                if (p != nullptr && bytes > 0)
                    regs.emplace_back(p, bytes);
            };

            // Default is to pin all common buffers
            try
            {
                // Person data
                try_add((void *)person.id.data(), person.id.size() * sizeof(decltype(person.id)::value_type));
                // knowsLg
                try_add((void *)knowsLg.offset.data(), knowsLg.offset.size() * sizeof(decltype(knowsLg.offset)::value_type));
                try_add((void *)knowsLg.value.data(), knowsLg.value.size() * sizeof(decltype(knowsLg.value)::value_type));
                // knowsSm
                try_add((void *)knowsSm.offset.data(), knowsSm.offset.size() * sizeof(decltype(knowsSm.offset)::value_type));
                try_add((void *)knowsSm.value.data(), knowsSm.value.size() * sizeof(decltype(knowsSm.value)::value_type));
                // interestBy
                try_add((void *)interestBy.offset.data(), interestBy.offset.size() * sizeof(decltype(interestBy.offset)::value_type));
                try_add((void *)interestBy.value.data(), interestBy.value.size() * sizeof(decltype(interestBy.value)::value_type));

                // Post data
                try_add((void *)post.creationDate.data(), post.creationDate.size() * sizeof(decltype(post.creationDate)::value_type));
                try_add((void *)post.length.data(), post.length.size() * sizeof(decltype(post.length)::value_type));
                // Post->Comment mapping
                // try_add((void *)postCmt.map.data(), postCmt.map.size() * sizeof(decltype(postCmt.map)::value_type));
                try_add((void *)postCmt.offset.data(), postCmt.offset.size() * sizeof(decltype(postCmt.offset)::value_type));
                try_add((void *)postCmt.num.data(), postCmt.num.size() * sizeof(decltype(postCmt.num)::value_type));
                // Person->Post edges
                try_add((void *)personPost.offset.data(), personPost.offset.size() * sizeof(decltype(personPost.offset)::value_type));
                try_add((void *)personPost.value.data(), personPost.value.size() * sizeof(decltype(personPost.value)::value_type));
                // postLikers
                try_add((void *)postLikers.offset.data(), postLikers.offset.size() * sizeof(decltype(postLikers.offset)::value_type));
                try_add((void *)postLikers.value.data(), postLikers.value.size() * sizeof(decltype(postLikers.value)::value_type));
                // postTag
                try_add((void *)postTag.offset.data(), postTag.offset.size() * sizeof(decltype(postTag.offset)::value_type));
                try_add((void *)postTag.value.data(), postTag.value.size() * sizeof(decltype(postTag.value)::value_type));
                // taggedPost
                try_add((void *)taggedPost.offset.data(), taggedPost.offset.size() * sizeof(decltype(taggedPost.offset)::value_type));
                try_add((void *)taggedPost.value.data(), taggedPost.value.size() * sizeof(decltype(taggedPost.value)::value_type));

                // Comment data
                try_add((void *)comment.creationDate.data(), comment.creationDate.size() * sizeof(decltype(comment.creationDate)::value_type));
                try_add((void *)comment.length.data(), comment.length.size() * sizeof(decltype(comment.length)::value_type));
                // cmtSubCmt
                // try_add((void *)cmtSubCmt.map.data(), cmtSubCmt.map.size() * sizeof(decltype(cmtSubCmt.map)::value_type));
                try_add((void *)cmtSubCmt.offset.data(), cmtSubCmt.offset.size() * sizeof(decltype(cmtSubCmt.offset)::value_type));
                try_add((void *)cmtSubCmt.num.data(), cmtSubCmt.num.size() * sizeof(decltype(cmtSubCmt.num)::value_type));
                // Person->Comment edges
                try_add((void *)personCmt.offset.data(), personCmt.offset.size() * sizeof(decltype(personCmt.offset)::value_type));
                try_add((void *)personCmt.value.data(), personCmt.value.size() * sizeof(decltype(personCmt.value)::value_type));
                // cmtLikers
                try_add((void *)cmtLikers.offset.data(), cmtLikers.offset.size() * sizeof(decltype(cmtLikers.offset)::value_type));
                try_add((void *)cmtLikers.value.data(), cmtLikers.value.size() * sizeof(decltype(cmtLikers.value)::value_type));
                // cmtTag
                try_add((void *)cmtTag.offset.data(), cmtTag.offset.size() * sizeof(decltype(cmtTag.offset)::value_type));
                try_add((void *)cmtTag.value.data(), cmtTag.value.size() * sizeof(decltype(cmtTag.value)::value_type));
                // taggedCmt
                try_add((void *)taggedCmt.offset.data(), taggedCmt.offset.size() * sizeof(decltype(taggedCmt.offset)::value_type));
                try_add((void *)taggedCmt.value.data(), taggedCmt.value.size() * sizeof(decltype(taggedCmt.value)::value_type));
            }
            catch (...)
            {
                // If any dependent member types are not available
                return false;
            }

#ifdef __CUDACC__
            for (auto &pr : regs)
            {
                void *ptr = pr.first;
                size_t bytes = pr.second;
                if (ptr == nullptr || bytes == 0)
                    continue;
                cudaError_t rc = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
                if (rc != cudaSuccess)
                {
                    // rollback
                    for (void *p : pinnedPtrs)
                        cudaHostUnregister(p);
                    pinnedPtrs.clear();
                    hostPinned = false;
                    return false;
                }
                pinnedPtrs.push_back(ptr);
            }

            hostPinned = true;
            return true;
#else
            // CUDA headers not available at compile time
            return false;
#endif
        }

        // Unregister any pinned host pointers
        void unpinHostMemory()
        {
            if (!hostPinned)
                return;
#ifdef __CUDACC__
            for (void *p : pinnedPtrs)
            {
                if (p)
                    cudaHostUnregister(p);
            }
            pinnedPtrs.clear();
            hostPinned = false;
#else
            // CUDA headers not available
            pinnedPtrs.clear();
            hostPinned = false;
#endif
        }
    };

} // namespace BI
