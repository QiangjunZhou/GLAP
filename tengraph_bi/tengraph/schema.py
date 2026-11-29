"""LDBC SNB BI schema subset required by the TenGraph query plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple


@dataclass(frozen=True)
class VertexSpec:
    scope: str
    columns: Mapping[str, str]


@dataclass(frozen=True)
class EdgeSpec:
    scope: str
    source: str
    destination: str
    columns: Tuple[str, ...]


# Kinds are int, datetime, string, or bool_from_nonempty.
VERTEX_SPECS: Dict[str, VertexSpec] = {
    "Place": VertexSpec(
        "static",
        {"id": "int", "name": "string", "type": "string"},
    ),
    "Tag": VertexSpec(
        "static",
        {"id": "int", "name": "string"},
    ),
    "TagClass": VertexSpec(
        "static",
        {"id": "int", "name": "string"},
    ),
    "Person": VertexSpec(
        "dynamic",
        {
            "id": "int",
            "creationDate": "datetime",
            "firstName": "string",
            "lastName": "string",
        },
    ),
    "Forum": VertexSpec(
        "dynamic",
        {"id": "int", "creationDate": "datetime", "title": "string"},
    ),
    "Post": VertexSpec(
        "dynamic",
        {
            "id": "int",
            "creationDate": "datetime",
            "language": "string",
            "content": "string",
            "length": "int",
        },
    ),
    "Comment": VertexSpec(
        "dynamic",
        {
            "id": "int",
            "creationDate": "datetime",
            "content": "string",
            "length": "int",
        },
    ),
}


EDGE_SPECS: Dict[str, EdgeSpec] = {
    "Place_isPartOf_Place": EdgeSpec("static", "Place", "Place", ()),
    "Tag_hasType_TagClass": EdgeSpec("static", "Tag", "TagClass", ()),
    "Comment_hasCreator_Person": EdgeSpec(
        "dynamic", "Comment", "Person", ("creationDate",)
    ),
    "Comment_hasTag_Tag": EdgeSpec(
        "dynamic", "Comment", "Tag", ("creationDate",)
    ),
    "Comment_replyOf_Comment": EdgeSpec(
        "dynamic", "Comment", "Comment", ("creationDate",)
    ),
    "Comment_replyOf_Post": EdgeSpec(
        "dynamic", "Comment", "Post", ("creationDate",)
    ),
    "Forum_containerOf_Post": EdgeSpec(
        "dynamic", "Forum", "Post", ("creationDate",)
    ),
    "Forum_hasMember_Person": EdgeSpec(
        "dynamic", "Forum", "Person", ("creationDate",)
    ),
    "Forum_hasModerator_Person": EdgeSpec(
        "dynamic", "Forum", "Person", ("creationDate",)
    ),
    "Person_hasInterest_Tag": EdgeSpec(
        "dynamic", "Person", "Tag", ("creationDate",)
    ),
    "Person_isLocatedIn_City": EdgeSpec(
        "dynamic", "Person", "Place", ("creationDate",)
    ),
    "Person_knows_Person": EdgeSpec(
        "dynamic", "Person", "Person", ("creationDate",)
    ),
    "Person_likes_Comment": EdgeSpec(
        "dynamic", "Person", "Comment", ("creationDate",)
    ),
    "Person_likes_Post": EdgeSpec(
        "dynamic", "Person", "Post", ("creationDate",)
    ),
    "Post_hasCreator_Person": EdgeSpec(
        "dynamic", "Post", "Person", ("creationDate",)
    ),
    "Post_hasTag_Tag": EdgeSpec("dynamic", "Post", "Tag", ("creationDate",)),
}
