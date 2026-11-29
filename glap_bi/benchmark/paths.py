import os
from pathlib import Path


BENCHMARK_ROOT = Path(__file__).resolve().parent
GLAP_ROOT = BENCHMARK_ROOT.parent
REPO_ROOT = GLAP_ROOT.parent

DEFAULT_LDBC_ROOT = REPO_ROOT / "ldbc_snb_bi"
LDBC_ROOT = Path(os.environ.get("LDBC_ROOT", str(DEFAULT_LDBC_ROOT))).resolve()
LDBC_CYPHER_ROOT = Path(os.environ.get("LDBC_CYPHER_ROOT", str(LDBC_ROOT / "cypher"))).resolve()
LDBC_COMMON_ROOT = Path(os.environ.get("LDBC_COMMON_ROOT", str(LDBC_ROOT / "common"))).resolve()
LDBC_PARAMETERS_ROOT = Path(os.environ.get("LDBC_PARAMETERS_ROOT", str(LDBC_ROOT / "parameters"))).resolve()

BENCHMARK_QUERIES_ROOT = BENCHMARK_ROOT / "queries"
BENCHMARK_OUTPUT_ROOT = BENCHMARK_ROOT / "output"
BENCHMARK_SERVICE_SCRIPT = BENCHMARK_ROOT / "service.py"
