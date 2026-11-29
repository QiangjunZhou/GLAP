import unittest

import torch

from tengraph.operators import (
    anti_expand_into,
    distinct_rows,
    edge_exists,
    filter_rows,
    get_agent_tensor,
    index_spread,
    optional_expand,
    property_lookup,
    project_rows,
    stable_lexsort,
    top_k,
    traverse_neighbors,
)


class OperatorTests(unittest.TestCase):
    def test_index_spread_handles_zero_degree_and_repeated_inputs(self):
        degrees = torch.tensor([2, 0, 1, 3])
        indices = torch.tensor([3, 0, 3, 1])
        self.assertEqual(
            index_spread(indices, degrees).tolist(),
            [3, 4, 5, 0, 1, 3, 4, 5],
        )

    def test_traverse_neighbors_preserves_duplicate_sources(self):
        degrees = torch.tensor([2, 0, 1])
        destinations = torch.tensor([4, 5, 9])
        counts, neighbors = traverse_neighbors(
            torch.tensor([0, 1, 0, 2]), degrees, destinations
        )
        self.assertEqual(counts.tolist(), [2, 0, 2, 1])
        self.assertEqual(neighbors.tolist(), [4, 5, 4, 5, 9])

    def test_agent_tensor_and_edge_existence(self):
        source = torch.tensor([0, 0, 1, 2])
        destination = torch.tensor([2, 3, 3, 0])
        agents = get_agent_tensor((source, destination))
        self.assertEqual(agents[1].item(), agents[1].item())
        self.assertNotEqual(agents[0].item(), agents[1].item())

        degrees = torch.tensor([2, 1, 0])
        destinations = torch.tensor([1, 2, 2])
        exists = edge_exists(
            torch.tensor([0, 0, 1, 2]),
            torch.tensor([1, 2, 2, 1]),
            degrees,
            destinations,
        )
        self.assertEqual(exists.tolist(), [True, True, True, False])

    def test_optional_null_and_negative_expand(self):
        degrees = torch.tensor([1, 0, 2])
        destinations = torch.tensor([2, 0, 1])
        counts, values = optional_expand(
            torch.tensor([0, 1, 2]), degrees, destinations
        )
        self.assertEqual(counts.tolist(), [1, 1, 2])
        self.assertEqual(values.tolist(), [2, -1, 0, 1])
        self.assertEqual(
            anti_expand_into(
                torch.tensor([0, 1, 2]),
                torch.tensor([2, 0, 2]),
                degrees,
                destinations,
            ).tolist(),
            [False, True, True],
        )

    def test_cycle_existence(self):
        degrees = torch.tensor([1, 1, 1])
        destinations = torch.tensor([1, 2, 0])
        self.assertEqual(
            edge_exists(
                torch.tensor([0, 1, 2, 0]),
                torch.tensor([1, 2, 0, 2]),
                degrees,
                destinations,
            ).tolist(),
            [True, True, True, False],
        )

    def test_filter_projection_lookup_and_top_k(self):
        table = {
            "id": torch.tensor([2, 1, 3]),
            "value": torch.tensor([5, 9, 4]),
        }
        filtered = filter_rows(table, table["value"] >= 5)
        projected = project_rows(filtered, ("id",))
        self.assertEqual(projected["id"].tolist(), [2, 1])
        self.assertEqual(
            property_lookup(
                torch.tensor([10, 20, 30]),
                torch.tensor([2, -1, 0]),
                null_value=-99,
            ).tolist(),
            [30, -99, 10],
        )
        self.assertEqual(
            top_k((table["value"], table["id"]), (True, False), 2).tolist(),
            [1, 0],
        )

    def test_distinct_and_stable_ordering(self):
        first = torch.tensor([2, 1, 2, 1])
        second = torch.tensor([0, 9, 0, 8])
        rows, indices = distinct_rows((first, second))
        self.assertEqual(indices.tolist(), [3, 1, 0])
        self.assertEqual(
            list(zip(rows[0].tolist(), rows[1].tolist())),
            [(1, 8), (1, 9), (2, 0)],
        )

        order = stable_lexsort(
            (torch.tensor([1, 1, 0, 1]), torch.tensor([5, 5, 9, 4])),
            (False, True),
        )
        self.assertEqual(order.tolist(), [2, 0, 1, 3])


if __name__ == "__main__":
    unittest.main()
