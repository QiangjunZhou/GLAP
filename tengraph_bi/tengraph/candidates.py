"""Compressed path and tree candidate representations from TenGraph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, MutableMapping

import torch

from .operators import (
    index_spread_unfold,
    repetition_reduce,
    simple_unfold,
)


@dataclass
class CandidateColumn:
    values: torch.Tensor
    level: int


@dataclass
class PathCandidates:
    columns: MutableMapping[str, CandidateColumn] = field(default_factory=dict)
    repetitions: List[torch.Tensor] = field(default_factory=list)

    @classmethod
    def seed(cls, name: str, values: torch.Tensor) -> "PathCandidates":
        return cls(
            columns={name: CandidateColumn(values=values, level=0)},
            repetitions=[],
        )

    def append(
        self, name: str, values: torch.Tensor, parent_repetition: torch.Tensor
    ) -> None:
        self.repetitions.append(parent_repetition)
        self.columns[name] = CandidateColumn(values=values, level=len(self.repetitions))

    @property
    def highest_level(self) -> int:
        return len(self.repetitions)

    def unfold(self, name: str, target_level: int | None = None) -> torch.Tensor:
        column = self.columns[name]
        target = self.highest_level if target_level is None else target_level
        if target < column.level or target > self.highest_level:
            raise ValueError("invalid target level")
        result = column.values
        for level in range(column.level, target):
            result = torch.repeat_interleave(result, self.repetitions[level])
        return result

    def materialize(self) -> Dict[str, torch.Tensor]:
        return {name: self.unfold(name) for name in self.columns}

    def project(self, names: Iterable[str]) -> None:
        keep = set(names)
        self.columns = {
            name: column for name, column in self.columns.items() if name in keep
        }
        if not self.columns:
            self.repetitions = []
            return
        minimum = min(column.level for column in self.columns.values())
        if minimum > 0:
            reduced = repetition_reduce(self.repetitions[:minimum])
            self.repetitions = [reduced] + self.repetitions[minimum:]
            for column in self.columns.values():
                column.level = column.level - minimum + 1


@dataclass
class TreeNode:
    parent: str | None
    repetition: torch.Tensor | None
    columns: MutableMapping[str, torch.Tensor] = field(default_factory=dict)
    children: List[str] = field(default_factory=list)


@dataclass
class TreeCandidates:
    nodes: MutableMapping[str, TreeNode]
    root: str

    @classmethod
    def seed(
        cls, node: str, column: str, values: torch.Tensor
    ) -> "TreeCandidates":
        return cls(
            nodes={
                node: TreeNode(
                    parent=None,
                    repetition=None,
                    columns={column: values},
                )
            },
            root=node,
        )

    def add_child(
        self,
        parent: str,
        node: str,
        repetition: torch.Tensor,
        columns: Mapping[str, torch.Tensor],
    ) -> None:
        if node in self.nodes:
            raise ValueError(f"tree node already exists: {node}")
        self.nodes[node] = TreeNode(
            parent=parent,
            repetition=repetition,
            columns=dict(columns),
        )
        self.nodes[parent].children.append(node)

    def _materialize_node(
        self, node_name: str
    ) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
        node = self.nodes[node_name]
        output = dict(node.columns)
        node_size = next(iter(node.columns.values())).numel()
        if not node.children:
            return (
                output,
                torch.ones(
                    node_size,
                    dtype=torch.long,
                    device=next(iter(node.columns.values())).device,
                ),
            )

        accumulated = torch.ones(
            node_size,
            dtype=torch.long,
            device=next(iter(node.columns.values())).device,
        )
        for child_name in node.children:
            child_table, child_expansion = self._materialize_node(child_name)
            direct_repetition = self.nodes[child_name].repetition
            assert direct_repetition is not None
            effective_repetition = repetition_reduce(
                (direct_repetition, child_expansion)
            )
            for name, values in list(output.items()):
                output[name] = simple_unfold(
                    values, accumulated, effective_repetition
                )
            for name, values in child_table.items():
                output[name] = index_spread_unfold(
                    values, effective_repetition, accumulated
                )
            accumulated = accumulated * effective_repetition
        return output, accumulated

    def materialize(self) -> Dict[str, torch.Tensor]:
        table, _ = self._materialize_node(self.root)
        return table
