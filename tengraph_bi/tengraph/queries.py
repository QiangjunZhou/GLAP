"""Hand-authored LDBC BI plans using the TenGraph tensor operators."""

from __future__ import annotations

import datetime as dt
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from .operators import (
    get_agent_tensor,
    index_spread,
    stable_lexsort,
    traverse_neighbors,
)
from .storage import CUS, QueryContext


DAY_MS = 86_400_000
HOUR_MS = 3_600_000


def _sources(edge: CUS) -> torch.Tensor:
    return torch.repeat_interleave(
        torch.arange(
            edge.source_count,
            device=edge.degrees.device,
            dtype=torch.long,
        ),
        edge.degrees,
    )


def _edge_pairs(
    context: QueryContext, name: str, reverse: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    edge = context.edge(name, reverse)
    return _sources(edge), edge.destinations


def _find_string(context: QueryContext, vertex: str, column: str, value: str) -> np.ndarray:
    values = context.graph.vertex(vertex).strings[column]
    return np.flatnonzero(values == value).astype(np.int64, copy=False)


def _one_string_id(
    context: QueryContext, vertex: str, column: str, value: str
) -> int:
    matches = _find_string(context, vertex, column, value)
    if matches.size != 1:
        raise ValueError(
            f"expected one {vertex}.{column}={value!r}, found {matches.size}"
        )
    return int(matches[0])


def _one_country_id(context: QueryContext, value: str) -> int:
    matches = _find_string(context, "Place", "name", value)
    place_types = context.graph.vertex("Place").strings["type"]
    matches = matches[place_types[matches] == "Country"]
    if matches.size != 1:
        raise ValueError(
            f"expected one Country Place.name={value!r}, "
            f"found {matches.size}"
        )
    return int(matches[0])


def _pair_exists(
    query_source: torch.Tensor,
    query_destination: torch.Tensor,
    edge_source: torch.Tensor,
    edge_destination: torch.Tensor,
) -> torch.Tensor:
    if query_source.numel() == 0:
        return torch.empty(
            0, dtype=torch.bool, device=query_source.device
        )
    combined_source = torch.cat((query_source, edge_source))
    combined_destination = torch.cat((query_destination, edge_destination))
    agents = get_agent_tensor((combined_source, combined_destination))
    query_count = query_source.numel()
    return torch.isin(agents[:query_count], agents[query_count:])


def _distinct_columns(
    columns: Sequence[torch.Tensor],
) -> List[torch.Tensor]:
    if not columns or columns[0].numel() == 0:
        return [column.clone() for column in columns]
    agents = get_agent_tensor(columns)
    order = torch.argsort(agents, stable=True)
    sorted_agents = agents[order]
    keep = torch.ones(
        order.numel(), dtype=torch.bool, device=order.device
    )
    if keep.numel() > 1:
        keep[1:] = sorted_agents[1:] != sorted_agents[:-1]
    first_indices = order[keep]
    return [column[first_indices] for column in columns]


def _group_count(
    columns: Sequence[torch.Tensor],
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    if not columns or columns[0].numel() == 0:
        empty = torch.empty(
            0, dtype=torch.long, device=columns[0].device
        )
        return [empty.clone() for _ in columns], empty
    agents = get_agent_tensor(columns)
    unique_agents, inverse = torch.unique(
        agents, sorted=True, return_inverse=True
    )
    counts = torch.bincount(inverse, minlength=unique_agents.numel())
    first = torch.full(
        (unique_agents.numel(),),
        columns[0].numel(),
        dtype=torch.long,
        device=columns[0].device,
    )
    positions = torch.arange(columns[0].numel(), device=columns[0].device)
    first.scatter_reduce_(
        0, inverse, positions, reduce="amin", include_self=True
    )
    return [column[first] for column in columns], counts


def _all_message_values(
    context: QueryContext, column: str
) -> torch.Tensor:
    return torch.cat(
        (
            context.numeric("Post", column),
            context.numeric("Comment", column),
        )
    )


def _message_count(context: QueryContext) -> Tuple[int, int]:
    return (
        len(context.graph.vertex("Post")),
        len(context.graph.vertex("Comment")),
    )


def _message_creation(context: QueryContext) -> torch.Tensor:
    return _all_message_values(context, "creationDate")


def _message_creator(context: QueryContext) -> torch.Tensor:
    return torch.cat(
        (
            context.derived("postCreator"),
            context.derived("commentCreator"),
        )
    )


def _message_forum(context: QueryContext) -> torch.Tensor:
    return torch.cat(
        (
            context.derived("postForum"),
            context.derived("commentForum"),
        )
    )


def _message_root_post(context: QueryContext) -> torch.Tensor:
    post_count, _ = _message_count(context)
    return torch.cat(
        (
            torch.arange(
                post_count, dtype=torch.long, device=context.device
            ),
            context.derived("commentRootPost"),
        )
    )


def _message_tag_pairs(
    context: QueryContext,
) -> Tuple[torch.Tensor, torch.Tensor]:
    post_count, _ = _message_count(context)
    post, post_tag = _edge_pairs(context, "Post_hasTag_Tag")
    comment, comment_tag = _edge_pairs(context, "Comment_hasTag_Tag")
    return (
        torch.cat((post, comment + post_count)),
        torch.cat((post_tag, comment_tag)),
    )


def _messages_for_tag(
    context: QueryContext, tag: int
) -> torch.Tensor:
    post_count, _ = _message_count(context)
    tag_tensor = torch.tensor(
        [tag], dtype=torch.long, device=context.device
    )
    _, posts = traverse_neighbors(
        tag_tensor,
        context.edge("Post_hasTag_Tag", reverse=True).degrees,
        context.edge("Post_hasTag_Tag", reverse=True).destinations,
    )
    _, comments = traverse_neighbors(
        tag_tensor,
        context.edge("Comment_hasTag_Tag", reverse=True).degrees,
        context.edge("Comment_hasTag_Tag", reverse=True).destinations,
    )
    return torch.unique(torch.cat((posts, comments + post_count)))


def _like_pairs(
    context: QueryContext,
) -> Tuple[torch.Tensor, torch.Tensor]:
    post_count, _ = _message_count(context)
    post_liker, post = _edge_pairs(context, "Person_likes_Post")
    comment_liker, comment = _edge_pairs(context, "Person_likes_Comment")
    return (
        torch.cat((post_liker, comment_liker)),
        torch.cat((post, comment + post_count)),
    )


def _reply_pairs(
    context: QueryContext,
) -> Tuple[torch.Tensor, torch.Tensor]:
    post_count, _ = _message_count(context)
    comment_post, parent_post = _edge_pairs(
        context, "Comment_replyOf_Post"
    )
    comment_comment, parent_comment = _edge_pairs(
        context, "Comment_replyOf_Comment"
    )
    return (
        torch.cat(
            (comment_post + post_count, comment_comment + post_count)
        ),
        torch.cat((parent_post, parent_comment + post_count)),
    )


def _membership_pairs(
    context: QueryContext,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _edge_pairs(context, "Forum_hasMember_Person")


def _knows_pairs(
    context: QueryContext,
    with_dates: bool = False,
) -> Tuple[torch.Tensor, ...]:
    edge = context.edge("Person_knows_Person")
    source = _sources(edge)
    destination = edge.destinations
    sources = torch.cat((source, destination))
    destinations = torch.cat((destination, source))
    if with_dates:
        dates = edge.properties["creationDate"]
        return sources, destinations, torch.cat((dates, dates))
    return sources, destinations


def _date_string(milliseconds: int) -> str:
    value = dt.datetime.fromtimestamp(
        milliseconds / 1000.0, tz=dt.timezone.utc
    )
    return value.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+00:00"


def _message_like_counts(context: QueryContext) -> torch.Tensor:
    post = context.edge("Person_likes_Post", reverse=True).degrees
    comment = context.edge("Person_likes_Comment", reverse=True).degrees
    return torch.cat((post, comment))


def _message_reply_counts(context: QueryContext) -> torch.Tensor:
    post = context.edge("Comment_replyOf_Post", reverse=True).degrees
    comment = context.edge("Comment_replyOf_Comment", reverse=True).degrees
    return torch.cat((post, comment))


def query_1(context: QueryContext, parameters: dict) -> List[dict]:
    cutoff = int(parameters["datetime"])
    dates = _message_creation(context)
    years = _all_message_values(context, "creationDateYear")
    lengths = _all_message_values(context, "length")
    content = _all_message_values(context, "contentPresent")
    post_count, comment_count = _message_count(context)
    is_comment = torch.cat(
        (
            torch.zeros(
                post_count, dtype=torch.long, device=context.device
            ),
            torch.ones(
                comment_count, dtype=torch.long, device=context.device
            ),
        )
    )
    total = int((dates < cutoff).sum().item())
    mask = (dates < cutoff) & content
    category = torch.where(
        lengths < 40,
        0,
        torch.where(lengths < 80, 1, torch.where(lengths < 160, 2, 3)),
    ).to(torch.long)
    selected_year = years[mask]
    selected_comment = is_comment[mask]
    selected_category = category[mask]
    selected_length = lengths[mask]
    grouped, counts = _group_count(
        (selected_year, selected_comment, selected_category)
    )
    agents = get_agent_tensor(
        (selected_year, selected_comment, selected_category)
    )
    unique_agents, inverse = torch.unique(
        agents, sorted=True, return_inverse=True
    )
    sums = torch.zeros(
        unique_agents.numel(), dtype=torch.long, device=context.device
    )
    sums.scatter_add_(0, inverse, selected_length)

    rows = []
    for year, comment, length_category, count, length_sum in zip(
        grouped[0].cpu().tolist(),
        grouped[1].cpu().tolist(),
        grouped[2].cpu().tolist(),
        counts.cpu().tolist(),
        sums.cpu().tolist(),
    ):
        rows.append(
            {
                "year": int(year),
                "isComment": bool(comment),
                "lengthCategory": int(length_category),
                "messageCount": int(count),
                "averageMessageLength": float(length_sum) / int(count),
                "sumMessageLength": int(length_sum),
                "percentageOfMessages": (
                    float(count) / total if total else 0.0
                ),
            }
        )
    rows.sort(
        key=lambda row: (
            -row["year"],
            row["isComment"],
            row["lengthCategory"],
        )
    )
    return rows


def query_2(context: QueryContext, parameters: dict) -> List[dict]:
    tag_class = _one_string_id(
        context, "TagClass", "name", parameters["tagClass"]
    )
    class_tensor = torch.tensor(
        [tag_class], dtype=torch.long, device=context.device
    )
    _, tags = traverse_neighbors(
        class_tensor,
        context.edge("Tag_hasType_TagClass", reverse=True).degrees,
        context.edge("Tag_hasType_TagClass", reverse=True).destinations,
    )
    tags = torch.unique(tags)
    message, message_tag = _message_tag_pairs(context)
    dates = _message_creation(context)[message]
    selected = torch.isin(message_tag, tags)
    message_tag = message_tag[selected]
    dates = dates[selected]
    start = int(parameters["date"])
    middle = start + 100 * DAY_MS
    end = start + 200 * DAY_MS
    tag_count = len(context.graph.vertex("Tag"))
    count_one = torch.bincount(
        message_tag[(dates >= start) & (dates < middle)],
        minlength=tag_count,
    )
    count_two = torch.bincount(
        message_tag[(dates >= middle) & (dates < end)],
        minlength=tag_count,
    )
    names = context.graph.vertex("Tag").strings["name"]
    rows = []
    for tag in tags.cpu().tolist():
        first = int(count_one[tag].item())
        second = int(count_two[tag].item())
        rows.append(
            {
                "tag.name": str(names[tag]),
                "countWindow1": first,
                "countWindow2": second,
                "diff": abs(first - second),
            }
        )
    rows.sort(key=lambda row: (-row["diff"], row["tag.name"]))
    return rows[:100]


def query_3(context: QueryContext, parameters: dict) -> List[dict]:
    country = _one_country_id(context, parameters["country"])
    tag_class = _one_string_id(
        context, "TagClass", "name", parameters["tagClass"]
    )
    _, tags = traverse_neighbors(
        torch.tensor([tag_class], device=context.device),
        context.edge("Tag_hasType_TagClass", reverse=True).degrees,
        context.edge("Tag_hasType_TagClass", reverse=True).destinations,
    )
    message, tag = _message_tag_pairs(context)
    tagged = torch.isin(tag, tags)
    message = torch.unique(message[tagged])
    message_forum = _message_forum(context)[message]

    forum, moderator = _edge_pairs(
        context, "Forum_hasModerator_Person"
    )
    in_country = context.derived("personCountry")[moderator] == country
    forum = forum[in_country]
    moderator = moderator[in_country]
    if forum.numel() == 0 or message.numel() == 0:
        return []
    repetitions = torch.bincount(
        message_forum, minlength=len(context.graph.vertex("Forum"))
    )[forum]
    expanded_forum = torch.repeat_interleave(forum, repetitions)
    expanded_moderator = torch.repeat_interleave(moderator, repetitions)
    grouped, counts = _group_count(
        (expanded_forum, expanded_moderator)
    )

    forum_ids = context.ids("Forum")[grouped[0]].cpu().tolist()
    moderator_ids = context.ids("Person")[grouped[1]].cpu().tolist()
    forum_dates = context.numeric("Forum", "creationDate")[
        grouped[0]
    ].cpu().tolist()
    titles = context.graph.vertex("Forum").strings["title"]
    local_forums = grouped[0].cpu().tolist()
    rows = [
        {
            "forum.id": int(forum_id),
            "forum.title": str(titles[local_forum]),
            "forum.creationDate": _date_string(int(forum_date)),
            "person.id": int(person_id),
            "messageCount": int(count),
        }
        for forum_id, local_forum, forum_date, person_id, count in zip(
            forum_ids,
            local_forums,
            forum_dates,
            moderator_ids,
            counts.cpu().tolist(),
        )
    ]
    rows.sort(key=lambda row: (-row["messageCount"], row["forum.id"]))
    return rows[:20]


def query_4(context: QueryContext, parameters: dict) -> List[dict]:
    forum, member = _membership_pairs(context)
    created = context.numeric("Forum", "creationDate")
    selected = created[forum] > int(parameters["date"])
    forum = forum[selected]
    member = member[selected]
    country = context.derived("personCountry")[member]
    grouped, member_counts = _group_count((forum, country))
    forum_ids = context.ids("Forum")[grouped[0]]
    country_ids = context.ids("Place")[grouped[1]]
    order = stable_lexsort(
        (member_counts, forum_ids, country_ids),
        (True, False, False),
    )
    ordered_forums = grouped[0][order]
    top_forums = []
    seen = set()
    for forum_id in ordered_forums.cpu().tolist():
        if forum_id not in seen:
            top_forums.append(forum_id)
            seen.add(forum_id)
        if len(top_forums) == 100:
            break
    if not top_forums:
        return []
    top = torch.tensor(top_forums, device=context.device)
    all_forum, all_member = _membership_pairs(context)
    members = torch.unique(all_member[torch.isin(all_forum, top)])
    message_forum = _message_forum(context)
    creator = _message_creator(context)
    candidate_creator = creator[torch.isin(message_forum, top)]
    candidate_creator = candidate_creator[
        torch.isin(candidate_creator, members)
    ]
    person_count = len(context.graph.vertex("Person"))
    counts = torch.bincount(
        candidate_creator, minlength=person_count
    )
    result_people = members
    person_ids = context.ids("Person")[result_people]
    order = stable_lexsort(
        (counts[result_people], person_ids), (True, False)
    )[:100]
    result_people = result_people[order]
    ids = context.ids("Person")[result_people].cpu().tolist()
    dates = context.numeric("Person", "creationDate")[
        result_people
    ].cpu().tolist()
    values = counts[result_people].cpu().tolist()
    local = result_people.cpu().tolist()
    first = context.graph.vertex("Person").strings["firstName"]
    last = context.graph.vertex("Person").strings["lastName"]
    return [
        {
            "person.id": int(person_id),
            "person.firstName": str(first[person]),
            "person.lastName": str(last[person]),
            "person.creationDate": _date_string(int(date)),
            "messageCount": int(count),
        }
        for person, person_id, date, count in zip(local, ids, dates, values)
    ]


def query_5(context: QueryContext, parameters: dict) -> List[dict]:
    tag = _one_string_id(context, "Tag", "name", parameters["tag"])
    messages = _messages_for_tag(context, tag)
    creators = _message_creator(context)[messages]
    like_count = _message_like_counts(context)[messages]
    reply_count = _message_reply_counts(context)[messages]
    people, inverse = torch.unique(
        creators, sorted=True, return_inverse=True
    )
    message_count = torch.bincount(inverse, minlength=people.numel())
    likes = torch.zeros(
        people.numel(), dtype=torch.long, device=context.device
    )
    replies = torch.zeros_like(likes)
    likes.scatter_add_(0, inverse, like_count)
    replies.scatter_add_(0, inverse, reply_count)
    score = message_count + 2 * replies + 10 * likes
    ids = context.ids("Person")[people]
    order = stable_lexsort((score, ids), (True, False))[:100]
    rows = []
    for index in order.cpu().tolist():
        rows.append(
            {
                "person.id": int(ids[index].item()),
                "replyCount": int(replies[index].item()),
                "likeCount": int(likes[index].item()),
                "messageCount": int(message_count[index].item()),
                "score": int(score[index].item()),
            }
        )
    return rows


def query_6(context: QueryContext, parameters: dict) -> List[dict]:
    tag = _one_string_id(context, "Tag", "name", parameters["tag"])
    messages = _messages_for_tag(context, tag)
    creators = _message_creator(context)
    person_one = torch.unique(creators[messages])
    liker, liked_message = _like_pairs(context)
    relevant = torch.isin(liked_message, messages)
    pair_one = creators[liked_message[relevant]]
    pair_two = liker[relevant]
    pair_one, pair_two = _distinct_columns((pair_one, pair_two))

    popularity = torch.zeros(
        len(context.graph.vertex("Person")),
        dtype=torch.long,
        device=context.device,
    )
    popularity.scatter_add_(
        0,
        creators[liked_message],
        torch.ones_like(liked_message),
    )
    authority = torch.zeros_like(popularity)
    if pair_one.numel():
        authority.scatter_add_(0, pair_one, popularity[pair_two])
    ids = context.ids("Person")[person_one]
    values = authority[person_one]
    order = stable_lexsort((values, ids), (True, False))[:100]
    return [
        {
            "person1.id": int(ids[index].item()),
            "authorityScore": int(values[index].item()),
        }
        for index in order.cpu().tolist()
    ]


def query_7(context: QueryContext, parameters: dict) -> List[dict]:
    tag = _one_string_id(context, "Tag", "name", parameters["tag"])
    target_messages = _messages_for_tag(context, tag)
    reply, parent = _reply_pairs(context)
    comments = reply[torch.isin(parent, target_messages)]
    message_tag, tag_ids = _message_tag_pairs(context)
    has_target = torch.unique(message_tag[tag_ids == tag])
    comments = torch.unique(comments[~torch.isin(comments, has_target)])
    selected = torch.isin(message_tag, comments)
    related_message = message_tag[selected]
    related_tag = tag_ids[selected]
    related_message, related_tag = _distinct_columns(
        (related_message, related_tag)
    )
    tags, counts = torch.unique(
        related_tag, sorted=True, return_counts=True
    )
    names = context.graph.vertex("Tag").strings["name"]
    rows = [
        {"relatedTag.name": str(names[tag_id]), "count": int(count)}
        for tag_id, count in zip(tags.cpu().tolist(), counts.cpu().tolist())
    ]
    rows.sort(key=lambda row: (-row["count"], row["relatedTag.name"]))
    return rows[:100]


def query_8(context: QueryContext, parameters: dict) -> List[dict]:
    tag = _one_string_id(context, "Tag", "name", parameters["tag"])
    person_count = len(context.graph.vertex("Person"))
    interest_person, interest_tag = _edge_pairs(
        context, "Person_hasInterest_Tag"
    )
    interest = interest_person[interest_tag == tag]
    messages = _messages_for_tag(context, tag)
    dates = _message_creation(context)[messages]
    selected_messages = messages[
        (dates > int(parameters["startDate"]))
        & (dates < int(parameters["endDate"]))
    ]
    message_people = _message_creator(context)[selected_messages]
    score = torch.zeros(
        person_count, dtype=torch.long, device=context.device
    )
    score.scatter_add_(0, interest, torch.full_like(interest, 100))
    score.scatter_add_(
        0, message_people, torch.ones_like(message_people)
    )
    candidates = torch.unique(torch.cat((interest, message_people)))
    friend_source, friend = _knows_pairs(context)
    friend_totals = torch.zeros_like(score)
    friend_totals.scatter_add_(0, friend_source, score[friend])
    ids = context.ids("Person")[candidates]
    total = score[candidates] + friend_totals[candidates]
    order = stable_lexsort((total, ids), (True, False))[:100]
    return [
        {
            "person.id": int(ids[index].item()),
            "score": int(score[candidates[index]].item()),
            "friendsScore": int(friend_totals[candidates[index]].item()),
        }
        for index in order.cpu().tolist()
    ]


def query_9(context: QueryContext, parameters: dict) -> List[dict]:
    start = int(parameters["startDate"])
    end = int(parameters["endDate"])
    post_dates = context.numeric("Post", "creationDate")
    posts = torch.nonzero(
        (post_dates >= start) & (post_dates <= end), as_tuple=False
    ).flatten()
    comment_dates = context.numeric("Comment", "creationDate")
    comment = torch.nonzero(
        (comment_dates >= start) & (comment_dates <= end)
        & torch.isin(context.derived("commentRootPost"), posts),
        as_tuple=False,
    ).flatten()
    creators = context.derived("postCreator")[posts]
    people, thread_count = torch.unique(
        creators, sorted=True, return_counts=True
    )
    comment_people = context.derived("postCreator")[
        context.derived("commentRootPost")[comment]
    ]
    all_people = torch.cat((creators, comment_people))
    message_people, message_counts = torch.unique(
        all_people, sorted=True, return_counts=True
    )
    message_count_by_person = torch.zeros(
        len(context.graph.vertex("Person")),
        dtype=torch.long,
        device=context.device,
    )
    message_count_by_person[message_people] = message_counts
    ids = context.ids("Person")[people]
    values = message_count_by_person[people]
    order = stable_lexsort((values, ids), (True, False))[:100]
    local = people[order].cpu().tolist()
    ids_list = ids[order].cpu().tolist()
    threads = thread_count[order].cpu().tolist()
    messages_list = values[order].cpu().tolist()
    first = context.graph.vertex("Person").strings["firstName"]
    last = context.graph.vertex("Person").strings["lastName"]
    return [
        {
            "person.id": int(person_id),
            "person.firstName": str(first[person]),
            "person.lastName": str(last[person]),
            "threadCount": int(thread),
            "messageCount": int(message),
        }
        for person, person_id, thread, message in zip(
            local, ids_list, threads, messages_list
        )
    ]


def query_11(context: QueryContext, parameters: dict) -> List[dict]:
    country = _one_country_id(context, parameters["country"])
    source, destination, dates = _knows_pairs(context, with_dates=True)
    person_country = context.derived("personCountry")
    selected = (
        (person_country[source] == country)
        & (person_country[destination] == country)
        & (dates >= int(parameters["startDate"]))
        & (dates <= int(parameters["endDate"]))
    )
    source = source[selected]
    destination = destination[selected]
    original = context.ids("Person")
    smaller = original[source] < original[destination]
    source = source[smaller]
    destination = destination[smaller]
    source, destination = _distinct_columns((source, destination))
    if source.numel() == 0:
        return [{"count": 0}]
    person_count = len(context.graph.vertex("Person"))
    degrees = torch.bincount(source, minlength=person_count)
    order = torch.argsort(source, stable=True)
    sorted_destination = destination[order]
    counts = degrees[destination]
    expanded_a = torch.repeat_interleave(source, counts)
    expanded_b = torch.repeat_interleave(destination, counts)
    candidate_indices = index_spread(destination, degrees)
    expanded_c = sorted_destination[candidate_indices]
    close = _pair_exists(
        expanded_a, expanded_c, source, destination
    )
    triples = _distinct_columns(
        (
            expanded_a[close],
            expanded_b[close],
            expanded_c[close],
        )
    )
    return [{"count": int(triples[0].numel())}]


def query_12(context: QueryContext, parameters: dict) -> List[dict]:
    dates = _message_creation(context)
    lengths = _all_message_values(context, "length")
    content = _all_message_values(context, "contentPresent")
    roots = _message_root_post(context)
    languages = context.graph.vertex("Post").strings["language"]
    language_mask_cpu = np.isin(
        languages, np.asarray(parameters["languages"], dtype=object)
    )
    language_mask = context.tensor(language_mask_cpu)
    selected = (
        content
        & (lengths < int(parameters["lengthThreshold"]))
        & (dates > int(parameters["startDate"]))
        & language_mask[roots]
    )
    creators = _message_creator(context)[selected]
    counts = torch.bincount(
        creators, minlength=len(context.graph.vertex("Person"))
    )
    message_count, person_count = torch.unique(
        counts, sorted=True, return_counts=True
    )
    rows = [
        {
            "messageCount": int(messages),
            "personCount": int(people),
        }
        for messages, people in zip(
            message_count.cpu().tolist(), person_count.cpu().tolist()
        )
    ]
    rows.sort(
        key=lambda row: (-row["personCount"], -row["messageCount"])
    )
    return rows


def query_13(context: QueryContext, parameters: dict) -> List[dict]:
    country = _one_country_id(context, parameters["country"])
    end = int(parameters["endDate"])
    person_dates = context.numeric("Person", "creationDate")
    people = torch.nonzero(
        (context.derived("personCountry") == country)
        & (person_dates < end),
        as_tuple=False,
    ).flatten()
    message_creator = _message_creator(context)
    before_end = _message_creation(context) < end
    counts = torch.bincount(
        message_creator[before_end],
        minlength=len(context.graph.vertex("Person")),
    )
    end_date = dt.datetime.fromtimestamp(
        end / 1000.0, tz=dt.timezone.utc
    )
    years = context.numeric("Person", "creationDateYear")[people]
    months = context.numeric("Person", "creationDateMonth")[people]
    active_months = (
        12 * (end_date.year - years)
        + (end_date.month - months)
        + 1
    )
    zombies = people[counts[people] < active_months]
    liker, liked_message = _like_pairs(context)
    liked_creator = message_creator[liked_message]
    selected = torch.isin(liked_creator, zombies)
    liked_creator = liked_creator[selected]
    liker = liker[selected]
    zombie_like = torch.zeros(
        len(context.graph.vertex("Person")),
        dtype=torch.long,
        device=context.device,
    )
    total_like = torch.zeros_like(zombie_like)
    zombie_mask = torch.isin(liker, zombies)
    valid_liker = person_dates[liker] < end
    zombie_like.scatter_add_(
        0,
        liked_creator[zombie_mask],
        torch.ones_like(liked_creator[zombie_mask]),
    )
    total_like.scatter_add_(
        0,
        liked_creator[valid_liker],
        torch.ones_like(liked_creator[valid_liker]),
    )
    total = total_like[zombies]
    score = torch.where(
        total == 0,
        torch.zeros_like(total, dtype=torch.float64),
        zombie_like[zombies].to(torch.float64)
        / total.to(torch.float64),
    )
    ids = context.ids("Person")[zombies]
    order = stable_lexsort((score, ids), (True, False))[:100]
    return [
        {
            "zombie.id": int(ids[index].item()),
            "zombieLikeCount": int(zombie_like[zombies[index]].item()),
            "totalLikeCount": int(total[index].item()),
            "zombieScore": float(score[index].item()),
        }
        for index in order.cpu().tolist()
    ]


def query_14(context: QueryContext, parameters: dict) -> List[dict]:
    country_one = _one_country_id(context, parameters["country1"])
    country_two = _one_country_id(context, parameters["country2"])
    person_one, person_two = _knows_pairs(context)
    person_country = context.derived("personCountry")
    selected = (
        (person_country[person_one] == country_one)
        & (person_country[person_two] == country_two)
    )
    person_one, person_two = _distinct_columns(
        (person_one[selected], person_two[selected])
    )
    if person_one.numel() == 0:
        return []

    reply, parent = _reply_pairs(context)
    creator = _message_creator(context)
    reply_creator = creator[reply]
    parent_creator = creator[parent]
    liker, liked_message = _like_pairs(context)
    liked_creator = creator[liked_message]
    pair_count = person_one.numel()
    reply_flags = _pair_exists(
        torch.cat((person_one, person_two)),
        torch.cat((person_two, person_one)),
        reply_creator,
        parent_creator,
    )
    like_flags = _pair_exists(
        torch.cat((person_one, person_two)),
        torch.cat((person_two, person_one)),
        liker,
        liked_creator,
    )
    score = (
        4
        * reply_flags[:pair_count].to(torch.long)
        + reply_flags[pair_count:].to(torch.long)
        + 10
        * like_flags[:pair_count].to(torch.long)
        + like_flags[pair_count:].to(torch.long)
    )
    cities = context.derived("personCity")[person_one]
    person_one_ids = context.ids("Person")[person_one]
    person_two_ids = context.ids("Person")[person_two]
    city_names = context.graph.vertex("Place").strings["name"]
    candidates = []
    for index, city in enumerate(cities.cpu().tolist()):
        candidates.append(
            (
                str(city_names[city]),
                -int(score[index].item()),
                int(person_one_ids[index].item()),
                int(person_two_ids[index].item()),
                int(score[index].item()),
            )
        )
    candidates.sort()
    city_best = {}
    for city, _, first, second, value in candidates:
        city_best.setdefault(city, (first, second, value))
    rows = [
        {
            "person1.id": first,
            "person2.id": second,
            "city1.name": city,
            "score": value,
        }
        for city, (first, second, value) in city_best.items()
    ]
    rows.sort(
        key=lambda row: (
            -row["score"],
            row["person1.id"],
            row["person2.id"],
        )
    )
    return rows[:100]


def _tag_day_creator_counts(
    context: QueryContext, tag_name: str, day: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    tag = _one_string_id(context, "Tag", "name", tag_name)
    messages = _messages_for_tag(context, tag)
    dates = _message_creation(context)[messages] // DAY_MS
    messages = messages[dates == day // DAY_MS]
    creators = _message_creator(context)[messages]
    return torch.unique(creators, sorted=True, return_counts=True)


def query_16(context: QueryContext, parameters: dict) -> List[dict]:
    people_a, count_a = _tag_day_creator_counts(
        context, parameters["tagA"], int(parameters["dateA"])
    )
    people_b, count_b = _tag_day_creator_counts(
        context, parameters["tagB"], int(parameters["dateB"])
    )
    friend_source, friend = _knows_pairs(context)
    limit = int(parameters["maxKnowsLimit"])

    def filter_people(people: torch.Tensor, counts: torch.Tensor):
        relevant = torch.isin(friend_source, people) & torch.isin(
            friend, people
        )
        pairs = _distinct_columns(
            (friend_source[relevant], friend[relevant])
        )
        friend_counts = torch.zeros(
            len(context.graph.vertex("Person")),
            dtype=torch.long,
            device=context.device,
        )
        if pairs[0].numel():
            friend_counts.scatter_add_(
                0, pairs[0], torch.ones_like(pairs[0])
            )
        keep = friend_counts[people] <= limit
        return people[keep], counts[keep]

    people_a, count_a = filter_people(people_a, count_a)
    people_b, count_b = filter_people(people_b, count_b)
    common = people_a[torch.isin(people_a, people_b)]
    person_count = len(context.graph.vertex("Person"))
    values_a = torch.zeros(
        person_count, dtype=torch.long, device=context.device
    )
    values_b = torch.zeros_like(values_a)
    values_a[people_a] = count_a
    values_b[people_b] = count_b
    ids = context.ids("Person")[common]
    total = values_a[common] + values_b[common]
    order = stable_lexsort((total, ids), (True, False))[:20]
    return [
        {
            "person.id": int(ids[index].item()),
            "messageCountA": int(values_a[common[index]].item()),
            "messageCountB": int(values_b[common[index]].item()),
        }
        for index in order.cpu().tolist()
    ]


def query_17(context: QueryContext, parameters: dict) -> List[dict]:
    tag = _one_string_id(context, "Tag", "name", parameters["tag"])
    tagged = _messages_for_tag(context, tag)
    reply, parent = _reply_pairs(context)
    selected = torch.isin(reply, tagged) & torch.isin(parent, tagged)
    comment = reply[selected]
    message_two = parent[selected]
    creator = _message_creator(context)
    person_two = creator[comment]
    person_three = creator[message_two]
    different = person_two != person_three
    message_two = message_two[different]
    person_two = person_two[different]
    person_three = person_three[different]
    if message_two.numel() == 0:
        return []

    member_reverse = context.edge(
        "Forum_hasMember_Person", reverse=True
    )
    counts, forums = traverse_neighbors(
        person_two, member_reverse.degrees, member_reverse.destinations
    )
    expanded_message_two = torch.repeat_interleave(message_two, counts)
    expanded_person_three = torch.repeat_interleave(person_three, counts)
    is_member = _pair_exists(
        forums,
        expanded_person_three,
        *_membership_pairs(context),
    )
    forum_one = forums[is_member]
    message_two = expanded_message_two[is_member]
    if forum_one.numel() == 0:
        return []

    tagged_forum = _message_forum(context)[tagged]
    order = torch.argsort(tagged_forum, stable=True)
    sorted_tagged = tagged[order]
    sorted_forum = tagged_forum[order]
    forum_count = len(context.graph.vertex("Forum"))
    degrees = torch.bincount(sorted_forum, minlength=forum_count)
    repetitions = degrees[forum_one]
    expanded_forum_one = torch.repeat_interleave(
        forum_one, repetitions
    )
    expanded_message_two = torch.repeat_interleave(
        message_two, repetitions
    )
    message_one_indices = index_spread(forum_one, degrees)
    message_one = sorted_tagged[message_one_indices]
    forum_two = _message_forum(context)[expanded_message_two]
    person_one = creator[message_one]
    dates = _message_creation(context)
    valid = (
        (expanded_forum_one != forum_two)
        & (
            dates[expanded_message_two]
            > dates[message_one] + int(parameters["delta"]) * HOUR_MS
        )
    )
    member_forum, member_person = _membership_pairs(context)
    valid &= ~_pair_exists(
        forum_two,
        person_one,
        member_forum,
        member_person,
    )
    person_one, message_two = _distinct_columns(
        (person_one[valid], expanded_message_two[valid])
    )
    people, counts = torch.unique(
        person_one, sorted=True, return_counts=True
    )
    ids = context.ids("Person")[people]
    order = stable_lexsort((counts, ids), (True, False))[:10]
    return [
        {
            "person1.id": int(ids[index].item()),
            "messageCount": int(counts[index].item()),
        }
        for index in order.cpu().tolist()
    ]


def query_18(context: QueryContext, parameters: dict) -> List[dict]:
    tag = _one_string_id(context, "Tag", "name", parameters["tag"])
    interest_person, interest_tag = _edge_pairs(
        context, "Person_hasInterest_Tag"
    )
    interested = torch.unique(interest_person[interest_tag == tag])
    source, destination = _knows_pairs(context)
    person_count = len(context.graph.vertex("Person"))
    order = torch.argsort(source, stable=True)
    sorted_destination = destination[order]
    degrees = torch.bincount(source, minlength=person_count)

    first_counts = degrees[interested]
    person_one = torch.repeat_interleave(interested, first_counts)
    mutual = sorted_destination[index_spread(interested, degrees)]
    second_counts = degrees[mutual]
    person_two = sorted_destination[index_spread(mutual, degrees)]
    person_one = torch.repeat_interleave(person_one, second_counts)
    mutual = torch.repeat_interleave(mutual, second_counts)
    valid = (
        (person_one != person_two)
        & torch.isin(person_two, interested)
        & ~_pair_exists(
            person_one, person_two, source, destination
        )
    )
    person_one, person_two, mutual = _distinct_columns(
        (person_one[valid], person_two[valid], mutual[valid])
    )
    grouped, counts = _group_count((person_one, person_two))
    first_ids = context.ids("Person")[grouped[0]]
    second_ids = context.ids("Person")[grouped[1]]
    order = stable_lexsort(
        (counts, first_ids, second_ids), (True, False, False)
    )[:20]
    return [
        {
            "person1.id": int(first_ids[index].item()),
            "person2.id": int(second_ids[index].item()),
            "mutualFriendCount": int(counts[index].item()),
        }
        for index in order.cpu().tolist()
    ]


QUERY_PLANS: Dict[int, Callable[[QueryContext, dict], List[dict]]] = {
    1: query_1,
    2: query_2,
    3: query_3,
    4: query_4,
    5: query_5,
    6: query_6,
    7: query_7,
    8: query_8,
    9: query_9,
    11: query_11,
    12: query_12,
    13: query_13,
    14: query_14,
    16: query_16,
    17: query_17,
    18: query_18,
}


SUPPORTED_VARIANTS = {
    "1",
    "2a",
    "2b",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8a",
    "8b",
    "9",
    "11",
    "12",
    "13",
    "14a",
    "14b",
    "16a",
    "16b",
    "17",
    "18",
}


def execute_query(
    context: QueryContext, query_variant: str, parameters: dict
) -> List[dict]:
    variant = str(query_variant)
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"unsupported query variant: {variant}")
    number = int("".join(character for character in variant if character.isdigit()))
    return QUERY_PLANS[number](context, parameters)
