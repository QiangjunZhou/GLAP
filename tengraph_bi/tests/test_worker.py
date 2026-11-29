import unittest

import torch

from tengraph.worker import _error_response


class WorkerErrorTests(unittest.TestCase):
    def test_structured_error_statuses(self):
        self.assertEqual(
            _error_response(torch.cuda.OutOfMemoryError("full"))["status"],
            "OOM",
        )
        self.assertEqual(
            _error_response(TimeoutError("slow"))["status"], "timeout"
        )
        self.assertEqual(
            _error_response(ValueError("unsupported query variant"))[
                "status"
            ],
            "unsupported",
        )
        self.assertEqual(
            _error_response(ValueError("bad data"))["status"], "error"
        )


if __name__ == "__main__":
    unittest.main()
