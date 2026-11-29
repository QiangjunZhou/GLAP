import unittest
from pathlib import Path

from tengraph.parameters import ParameterStore


class ParameterTests(unittest.TestCase):
    def test_official_parameter_types(self):
        repo_root = Path(__file__).resolve().parents[2]
        store = ParameterStore(
            repo_root / "glap_bi" / "dataset" / "ldbc" / "parameters"
        )
        row = store.get("10", "12", 0)
        self.assertIsInstance(row["startDate"], int)
        self.assertEqual(row["lengthThreshold"], 115)
        self.assertEqual(row["languages"], ["es", "pt", "zh"])


if __name__ == "__main__":
    unittest.main()
