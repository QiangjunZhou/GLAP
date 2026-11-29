import unittest

import torch

from tengraph.candidates import PathCandidates, TreeCandidates


class CandidateTests(unittest.TestCase):
    def test_path_candidate_unfold(self):
        path = PathCandidates.seed("a", torch.tensor([10, 20]))
        path.append("b", torch.tensor([1, 2, 3]), torch.tensor([2, 1]))
        path.append("c", torch.tensor([7, 8, 9, 10]), torch.tensor([1, 2, 1]))
        table = path.materialize()
        self.assertEqual(table["a"].tolist(), [10, 10, 10, 20])
        self.assertEqual(table["b"].tolist(), [1, 2, 2, 3])
        self.assertEqual(table["c"].tolist(), [7, 8, 9, 10])

    def test_tree_candidate_cartesian_unfold(self):
        tree = TreeCandidates.seed("root", "root_value", torch.tensor([10, 20]))
        tree.add_child(
            "root",
            "left",
            torch.tensor([2, 1]),
            {"left_value": torch.tensor([1, 2, 3])},
        )
        tree.add_child(
            "root",
            "right",
            torch.tensor([1, 2]),
            {"right_value": torch.tensor([4, 5, 6])},
        )
        table = tree.materialize()
        self.assertEqual(table["root_value"].tolist(), [10, 10, 20, 20])
        self.assertEqual(table["left_value"].tolist(), [1, 2, 3, 3])
        self.assertEqual(table["right_value"].tolist(), [4, 4, 5, 6])

    def test_nested_tree_candidate_unfold(self):
        tree = TreeCandidates.seed("root", "root_value", torch.tensor([10, 20]))
        tree.add_child(
            "root",
            "child",
            torch.tensor([2, 1]),
            {"child_value": torch.tensor([1, 2, 3])},
        )
        tree.add_child(
            "child",
            "grandchild",
            torch.tensor([1, 2, 1]),
            {"grandchild_value": torch.tensor([7, 8, 9, 10])},
        )
        table = tree.materialize()
        self.assertEqual(table["root_value"].tolist(), [10, 10, 10, 20])
        self.assertEqual(table["child_value"].tolist(), [1, 2, 2, 3])
        self.assertEqual(
            table["grandchild_value"].tolist(), [7, 8, 9, 10]
        )


if __name__ == "__main__":
    unittest.main()
