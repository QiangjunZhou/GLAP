# TenGraph reproduction

This directory reproduces the TenGraph storage layout, eager tensor operators, compressed candidates, and the 20 LDBC SNB BI variants supported by TenGraph:

`1,2a,2b,3,4,5,6,7,8a,8b,9,11,12,13,14a,14b,16a,16b,17,18`.

It contains its own service, benchmark adapter, query proxy, lifecycle scripts, results, and tests. The only GLAP runtime file it sources is `../glap_bi/benchmark/scripts/vars.sh`, so both systems use the same Neo4j container, version, ports, APOC configuration, memory defaults, and volumes.

## Build and data

Run all commands from this directory:

```bash
cd tengraph_bi
python3 -m pip install -r requirements.txt
```

Only the shared read-only `initial_snapshot` is loaded:

- `../glap_bi/dataset/ldbc/bi10/composite-projected-fk/initial_snapshot`
- `../glap_bi/dataset/ldbc/bi100/composite-projected-fk/initial_snapshot`

Official parameters come from `../glap_bi/dataset/ldbc/parameters/parameters-sf<sf>`. The loader builds
continuous per-type vertex IDs, numeric property tensors, string NumPy columns, and forward/reverse CUS edge tensors. Cached graphs and manifests are stored below `results/cache/sf<sf>`. Each manifest records the source inventory and fingerprint, row counts, schema, dtypes, and cache version. The loader, engine, and service share this cache root.

All generated TenGraph artifacts use this layout:

```text
results/
├── cache/sf<sf>/
│   ├── graph.pkl
│   └── manifest.json
├── benchmark-sf<sf>/benchmark/
│   ├── summary.csv
│   ├── coverage.csv
│   └── output-sf<sf>/<cpu|gpu>/<query>/
├── correctness/sf<sf>.json
└── summary/sf<sf>/
```

Preprocess either scale factor explicitly:

```bash
python3 -m tengraph.loader --sf 10
python3 -m tengraph.loader --sf 100
```

Set `TENGRAPH_CACHE_ROOT` to override the shared cache root for both loader and service. A relative value is always resolved from the `tengraph_bi` directory.
An explicit loader `--cache-root` takes precedence over the environment variable.

## Start and stop

The default LDBC Cypher repository is `../ldbc_snb_bi/cypher`. For any other layout, select it explicitly; neither TenGraph nor GLAP's `vars.sh` probes machine-specific alternatives:

```bash
cd tengraph_bi
export LDBC_CYPHER_ROOT=/path/to/ldbc_snb_bi/cypher
bash scripts/start.sh
curl http://127.0.0.1:8081/health
```

`start.sh` starts the TenGraph service and the shared Neo4j/APOC proxy.
Repeating it is idempotent and does not create duplicate processes or containers.

Stop the complete TenGraph stack with:

```bash
bash scripts/stop.sh
```

`stop.sh` always stops the shared Neo4j container, even if another stack started it.

The public endpoints are:

- `GET /health`
- `POST /tengraph/warmup`
- `POST /tengraph/query`

A query request is:

```json
{"query":"4","sf":"10","param_index":0,"mode":"cpu","config":{}}
```

`mode` is `cpu` or `gpu`. GPU OOM is returned as a structured `OOM` status and never falls back to CPU.

## Benchmark and validation

With the stack running:

```bash
SF=10 bash scripts/benchmark.sh
SF=100 bash scripts/benchmark.sh
```

The standalone adapter executes:

`client → Neo4j/APOC → TenGraph service → worker → JSON → normalization`.

For each query and device it runs the first three official parameters once for warmup, then the first 30 once for measurement, matching GLAP. `--test` runs one warmup and one measured parameter; `--pgtuning` runs three warmup and 100 measured parameters. The formal primary metric is `end_to_end_ms`; timings, component breakdowns, normalized rows, and structured
statuses are written to:

```text
results/benchmark-sf<sf>/benchmark/output-sf<sf>/<cpu|gpu>/<query>/
```

After the benchmark completes, `summary.csv` and `coverage.csv` are generated in
`results/benchmark-sf<sf>/benchmark/`. 

Set `TENGRAPH_OUTPUT_ROOT` or `--output-root DIR` to choose a result root;
the explicit argument takes precedence. Like GLAP, the driver adds
`benchmark/output-sf<sf>/` below that root (`query/` for `--experiment query`).
This replaces the former override behavior, which added only `output-sf<sf>/`.

Rebuild both reports from existing files without running queries:

```bash
python3 scripts/benchmark_summary.py --root results/benchmark-sf100/benchmark
```

The same command works on the old layout with `--root results/benchmark`.
Use `--expected-parameters 1` for smoke results or `100` for parameter tuning.
Report files are deterministically overwritten.

For a one-parameter end-to-end smoke:

```bash
SF=10 TENGRAPH_MODES=cpu bash scripts/benchmark.sh \
  --query-variant 12 --test --output-root ../tmp/tengraph-q12
```

Compare normalized rows against a GLAP run:

```bash
python3 scripts/compare_results.py \
  --glap-root /path/to/glap-output-sf10/auto \
  --tengraph-cpu-root results/benchmark-sf10/benchmark/output-sf10/cpu \
  --tengraph-gpu-root results/benchmark-sf10/benchmark/output-sf10/gpu \
  --output results/correctness/sf10.json
```

Summarize raw timings, mean/median/P95, coverage, geometric-mean speedups, and win rates:

```bash
python3 scripts/summarize.py \
  --glap-root /path/to/glap-output-sf10/auto \
  --tengraph-root results/benchmark-sf10/benchmark/output-sf10 \
  --output results/summary/sf10
```

Run unit tests:

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## Measurement boundary

CPU and GPU use the same eager tensor plans. In GPU mode, only graph tensors needed by the current query are copied to the GPU. For both SF10 and SF100, host-to-device and device-to-host transfers and synchronization are included in `end_to_end_ms`. This differs from the paper's SF10 setup, where graph data is kept resident on the GPU.
