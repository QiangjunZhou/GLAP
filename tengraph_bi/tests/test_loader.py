import unittest
from pathlib import Path

from tengraph.loader import load_snapshot


class LoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parents[2]
        cls.snapshot = (
            repo_root
            / "glap_bi"
            / "dataset"
            / "ldbc"
            / "gen"
            / "datagen"
            / "out-sf0.003-neo4j"
            / "graphs"
            / "csv"
            / "bi"
            / "composite-projected-fk"
            / "initial_snapshot"
        )
        if not cls.snapshot.exists():
            raise unittest.SkipTest("SF0.003 smoke snapshot is unavailable")
        cls.graph = load_snapshot(cls.snapshot, "0.003")

    def test_real_headerless_csv_snapshot(self):
        self.assertGreater(len(self.graph.vertex("Person")), 0)
        self.assertGreater(
            self.graph.edge("Person_knows_Person").edge_count, 0
        )

    def test_reply_chain_and_location_derivations(self):
        self.assertTrue(
            bool((self.graph.derived["commentRootPost"] >= 0).all())
        )
        self.assertTrue(
            bool((self.graph.derived["personCountry"] >= 0).all())
        )


if __name__ == "__main__":
    unittest.main()
