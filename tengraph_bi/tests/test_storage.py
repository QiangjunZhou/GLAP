import unittest

import numpy as np
import torch

from tengraph.storage import VertexTable


class StorageTests(unittest.TestCase):
    def test_original_id_lookup(self):
        table = VertexTable(ids=torch.tensor([10, 20, 30]))
        self.assertEqual(
            table.lookup(np.array([30, 10, 20])).tolist(),
            [2, 0, 1],
        )
        with self.assertRaisesRegex(ValueError, "unknown vertex IDs"):
            table.lookup(np.array([40]))


if __name__ == "__main__":
    unittest.main()
