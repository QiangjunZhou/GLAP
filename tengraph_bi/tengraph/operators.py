"""Tensor algorithms described in the TenGraph paper."""

from __future__ import annotations

from typing import Iterable, List, Mapping, Sequence, Tuple

import torch


def _empty_long(device: torch.device) -> torch.Tensor:
    return torch.empty(0, dtype=torch.long, device=device)


def index_spread(indices: torch.Tensor, repetitions: torch.Tensor) -> torch.Tensor:
    """Spread segment indices into flat value indices (TenGraph Algorithm 2)."""
    indices = indices.to(dtype=torch.long)
    repetitions = repetitions.to(dtype=torch.long)
    if indices.numel() == 0:
        return _empty_long(indices.device)

    out_rpt = repetitions[indices]
    total = int(out_rpt.sum().item())
    if total == 0:
        return _empty_long(indices.device)

    cumulative = torch.cumsum(repetitions, dim=0)
    starts = cumulative[indices] - out_rpt
    result_cumulative = torch.cumsum(out_rpt, dim=0)
    result_starts = result_cumulative - out_rpt
    expanded_starts = torch.repeat_interleave(starts, out_rpt)
    expanded_result_starts = torch.repeat_interleave(result_starts, out_rpt)
    offsets = torch.arange(total, device=indices.device) - expanded_result_starts
    return expanded_starts + offsets


def traverse_neighbors(
    input_ids: torch.Tensor,
    degrees: torch.Tensor,
    destinations: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Traverse a batch with the virtual-source-ID CUS optimization."""
    input_ids = input_ids.to(dtype=torch.long)
    if input_ids.numel() == 0:
        return (
            torch.empty_like(input_ids),
            _empty_long(input_ids.device),
        )
    counts = degrees[input_ids]
    destination_indices = index_spread(input_ids, degrees)
    return counts, destinations[destination_indices]


def expand(
    input_ids: torch.Tensor,
    degrees: torch.Tensor,
    destinations: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return traverse_neighbors(input_ids, degrees, destinations)


def expand_into(
    source_ids: torch.Tensor,
    destination_ids: torch.Tensor,
    degrees: torch.Tensor,
    destinations: torch.Tensor,
) -> torch.Tensor:
    return edge_exists(
        source_ids, destination_ids, degrees, destinations
    )


def anti_expand_into(
    source_ids: torch.Tensor,
    destination_ids: torch.Tensor,
    degrees: torch.Tensor,
    destinations: torch.Tensor,
) -> torch.Tensor:
    return ~expand_into(
        source_ids, destination_ids, degrees, destinations
    )


def optional_expand(
    input_ids: torch.Tensor,
    degrees: torch.Tensor,
    destinations: torch.Tensor,
    null_value: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    input_ids = input_ids.to(torch.long)
    counts = degrees[input_ids]
    optional_counts = torch.clamp(counts, min=1)
    parent_rows = torch.repeat_interleave(
        torch.arange(input_ids.numel(), device=input_ids.device),
        optional_counts,
    )
    output = torch.full(
        (parent_rows.numel(),),
        null_value,
        dtype=torch.long,
        device=input_ids.device,
    )
    non_null = counts[parent_rows] > 0
    if bool(non_null.any()):
        output[non_null] = destinations[
            index_spread(input_ids[counts > 0], degrees)
        ]
    return optional_counts, output


def get_agent_tensor(
    tensors: Sequence[torch.Tensor],
    ascending: Sequence[bool] | None = None,
) -> torch.Tensor:
    """Encode equal tuples as equal integer values (TenGraph Algorithm 4)."""
    if not tensors:
        raise ValueError("get_agent_tensor requires at least one tensor")
    length = tensors[0].numel()
    if any(t.numel() != length for t in tensors):
        raise ValueError("all tensors must have equal length")
    if ascending is None:
        ascending = [True] * len(tensors)
    if len(ascending) != len(tensors):
        raise ValueError("ascending must match tensors")

    device = tensors[0].device
    agent = torch.zeros(length, dtype=torch.long, device=device)
    for tensor, is_ascending in reversed(list(zip(tensors, ascending))):
        values = tensor.to(dtype=torch.long)
        _, ranks = torch.unique(values, sorted=True, return_inverse=True)
        if not is_ascending and ranks.numel():
            ranks = ranks.max() - ranks
        base = int(agent.max().item()) + 1 if agent.numel() else 1
        max_rank = int(ranks.max().item()) if ranks.numel() else 0
        if max_rank and base > torch.iinfo(torch.long).max // (max_rank + 1):
            # Re-rank the current prefix before extending it.
            _, agent = torch.unique(agent, sorted=True, return_inverse=True)
            base = int(agent.max().item()) + 1 if agent.numel() else 1
        agent = agent + base * ranks
    return agent


def edge_exists(
    source_ids: torch.Tensor,
    destination_ids: torch.Tensor,
    edge_degrees: torch.Tensor,
    edge_destinations: torch.Tensor,
) -> torch.Tensor:
    """Check a batch of vertex pairs using an agent tensor and torch.isin."""
    if source_ids.numel() != destination_ids.numel():
        raise ValueError("source_ids and destination_ids must have equal length")
    if source_ids.numel() == 0:
        return torch.empty(0, dtype=torch.bool, device=source_ids.device)

    sources = torch.repeat_interleave(
        torch.arange(edge_degrees.numel(), device=edge_degrees.device),
        edge_degrees,
    )
    pair_source = torch.cat((source_ids.to(torch.long), sources))
    pair_destination = torch.cat(
        (destination_ids.to(torch.long), edge_destinations.to(torch.long))
    )
    agents = get_agent_tensor((pair_source, pair_destination))
    query_length = source_ids.numel()
    return torch.isin(agents[:query_length], agents[query_length:])


def repetition_reduce(repetitions: Sequence[torch.Tensor]) -> torch.Tensor:
    """Reduce multiple repetition levels into one (TenGraph Algorithm 5)."""
    if not repetitions:
        raise ValueError("repetition_reduce requires at least one tensor")
    if len(repetitions) == 1:
        return repetitions[0].clone()

    indices = torch.arange(
        repetitions[0].numel(),
        dtype=torch.long,
        device=repetitions[0].device,
    )
    for repetition in repetitions[:-1]:
        indices = torch.repeat_interleave(indices, repetition.to(torch.long))
    result = torch.zeros(
        repetitions[0].numel(),
        dtype=repetitions[-1].dtype,
        device=repetitions[-1].device,
    )
    if indices.numel():
        result.scatter_add_(0, indices, repetitions[-1])
    return result


def simple_unfold(
    left_child: torch.Tensor,
    left_repetition: torch.Tensor,
    right_repetition: torch.Tensor,
) -> torch.Tensor:
    """TenGraph Algorithm 6."""
    child_repetition = torch.repeat_interleave(
        right_repetition.to(torch.long), left_repetition.to(torch.long)
    )
    return torch.repeat_interleave(left_child, child_repetition)


def index_spread_unfold(
    left_child: torch.Tensor,
    left_repetition: torch.Tensor,
    right_repetition: torch.Tensor,
) -> torch.Tensor:
    """TenGraph Algorithm 7."""
    indices = torch.arange(
        left_repetition.numel(), device=left_repetition.device, dtype=torch.long
    )
    indices = torch.repeat_interleave(indices, right_repetition.to(torch.long))
    indices = index_spread(indices, left_repetition.to(torch.long))
    return left_child[indices]


def group_count(keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        return _empty_long(keys.device), _empty_long(keys.device)
    unique, inverse = torch.unique(keys.to(torch.long), sorted=True, return_inverse=True)
    counts = torch.bincount(inverse, minlength=unique.numel())
    return unique, counts


def group_sum(
    keys: torch.Tensor, values: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        return (
            _empty_long(keys.device),
            torch.empty(0, dtype=values.dtype, device=values.device),
        )
    unique, inverse = torch.unique(keys.to(torch.long), sorted=True, return_inverse=True)
    result = torch.zeros(unique.numel(), dtype=values.dtype, device=values.device)
    result.scatter_add_(0, inverse, values)
    return unique, result


def filter_rows(
    table: Mapping[str, torch.Tensor], mask: torch.Tensor
) -> dict[str, torch.Tensor]:
    return {name: values[mask] for name, values in table.items()}


def project_rows(
    table: Mapping[str, torch.Tensor], columns: Iterable[str]
) -> dict[str, torch.Tensor]:
    return {name: table[name] for name in columns}


def property_lookup(
    property_values: torch.Tensor,
    vertex_ids: torch.Tensor,
    null_value: int | float = 0,
) -> torch.Tensor:
    valid = vertex_ids >= 0
    output = torch.full(
        vertex_ids.shape,
        null_value,
        dtype=property_values.dtype,
        device=property_values.device,
    )
    if bool(valid.any()):
        output[valid] = property_values[vertex_ids[valid]]
    return output


def top_k(
    columns: Sequence[torch.Tensor],
    descending: Sequence[bool],
    limit: int,
) -> torch.Tensor:
    return stable_lexsort(columns, descending)[:limit]


def stable_lexsort(
    columns: Sequence[torch.Tensor], descending: Sequence[bool]
) -> torch.Tensor:
    """Stable lexicographic ordering using successive stable torch.argsort."""
    if not columns:
        raise ValueError("stable_lexsort requires columns")
    if len(columns) != len(descending):
        raise ValueError("descending must match columns")
    order = torch.arange(columns[0].numel(), device=columns[0].device)
    for column, reverse in reversed(list(zip(columns, descending))):
        order = order[
            torch.argsort(column[order], descending=reverse, stable=True)
        ]
    return order


def distinct_rows(columns: Sequence[torch.Tensor]) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Return lexicographically sorted distinct rows and original first indices."""
    if not columns:
        return [], torch.empty(0, dtype=torch.long)
    if columns[0].numel() == 0:
        return [column.clone() for column in columns], _empty_long(columns[0].device)
    agent = get_agent_tensor(columns)
    unique, inverse = torch.unique(agent, sorted=True, return_inverse=True)
    first = torch.full(
        (unique.numel(),),
        columns[0].numel(),
        dtype=torch.long,
        device=columns[0].device,
    )
    positions = torch.arange(columns[0].numel(), device=columns[0].device)
    first.scatter_reduce_(0, inverse, positions, reduce="amin", include_self=True)
    return [column[first] for column in columns], first
