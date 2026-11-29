import unittest

try:
    from . import test_loader
except ImportError:
    import test_loader

from tengraph.queries import _one_country_id, execute_query
from tengraph.storage import QueryContext


class PriorityQuerySmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_loader.LoaderTests.setUpClass()
        cls.graph = test_loader.LoaderTests.graph
        countries = [
            index
            for index, value in enumerate(
                cls.graph.vertex("Place").strings["type"]
            )
            if value == "Country"
        ]
        cls.country_one = str(
            cls.graph.vertex("Place").strings["name"][countries[0]]
        )
        cls.country_two = str(
            cls.graph.vertex("Place").strings["name"][countries[1]]
        )
        cls.tag = str(
            cls.graph.vertex("Tag").strings["name"][
                int(cls.graph.edge("Post_hasTag_Tag").destinations[0])
            ]
        )

    def run_query(self, variant, parameters):
        with QueryContext(self.graph, "cpu") as context:
            return execute_query(context, variant, parameters)

    def test_q4(self):
        rows = self.run_query("4", {"date": 0})
        self.assertTrue(rows)
        self.assertEqual(
            list(rows[0]),
            [
                "person.id",
                "person.firstName",
                "person.lastName",
                "person.creationDate",
                "messageCount",
            ],
        )

    def test_q12_includes_zero_count_group(self):
        rows = self.run_query(
            "12",
            {
                "startDate": 0,
                "lengthThreshold": 100000,
                "languages": ["en", "zh", "fr", "es", "ru", "ar", "hu"],
            },
        )
        self.assertTrue(rows)
        self.assertEqual(
            sum(row["personCount"] for row in rows),
            len(self.graph.vertex("Person")),
        )

    def test_q14_empty_result_is_supported(self):
        rows = self.run_query(
            "14a",
            {
                "country1": self.country_one,
                "country2": self.country_two,
            },
        )
        self.assertIsInstance(rows, list)

    def test_country_lookup_disambiguates_place_type(self):
        names = self.graph.vertex("Place").strings["name"]
        place_types = self.graph.vertex("Place").strings["type"]
        matches = [
            index
            for index, name in enumerate(names)
            if name == "Australia"
        ]
        self.assertEqual(
            {str(place_types[index]) for index in matches},
            {"Country", "Continent"},
        )
        with QueryContext(self.graph, "cpu") as context:
            country = _one_country_id(context, "Australia")
        self.assertEqual(str(place_types[country]), "Country")

    def test_q17_empty_result_is_supported(self):
        rows = self.run_query("17", {"tag": self.tag, "delta": 1})
        self.assertIsInstance(rows, list)


if __name__ == "__main__":
    unittest.main()
