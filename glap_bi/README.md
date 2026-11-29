# GLAP BI

This package contains GLAP and its Neo4j-facing LDBC SNB BI benchmark flow.

## Structure

- `include/glap/`: core library headers and the graph operation runtime.
- `include/glap_bi/ldbc_bi/`: C++/CUDA workload adapter and BI query implementations.
- `include/glap_bi/service/`: service protocol helpers.
- `benchmark/`: query driver, HTTP bridge, worker, ingestion, and memory profiling.
- `benchmark/scripts/`: environment configuration and bridge lifecycle scripts.
- `scripts/`: experiment entry points, including `run_experiments.sh`.
- `analysis/`: reusable CSV statistics, validation, and Python experiment drivers.

## Setup

```bash
cd glap_bi
export LDBC_ROOT=/path/to/ldbc_snb_bi
export SF=10
python3 -m pip install -r requirements.txt
```

Set `GLAP_PYTHON` to select a different Python environment for the complete suite. Use the same dataset and bridge checkout for the driver and GLAP worker.

## Individual experiments

Build and start the bridge before running an individual experiment:

```bash
make
bash benchmark/scripts/start.sh
bash scripts/benchmark.sh --test --query-variants 1 --glap-mode auto
bash benchmark/scripts/stop-all.sh
```

Other entry points include `ablation.sh`, `scheduler_sensitivity.sh`, `scale.sh`, `case_study.sh`, and `hardware_analysis.sh`.

## Complete experiment suite

Run the suite on an idle benchmark server, with the bridge stopped:

```bash
bash scripts/run_experiments.sh --dry-run
bash scripts/run_experiments.sh
```

This is the single complete-suite entry point. The wrapper invokes `analysis/run_experiments.py`, which builds the binaries and manages the bridge lifecycle.
Do not start the bridge manually before this flow. Queries use the first three parameters for warmup and the first 30 for measurement.

The dry run prints the plan without creating result directories, building binaries, or starting services. A real run uses a fresh `results/glap-vldb27/rerun-TIMESTAMP` directory. Use `--output-root DIR` to choose another nonexistent directory. Existing outputs are rejected.

| Experiment | Coverage |
| --- | --- |
| Main performance | SF100, all 28 variants, CPU/Auto/GPU, 30 parameters each |
| Internal performance reference | SF10, all 28 variants, CPU/Auto/GPU, for hardware analysis and internal comparisons |
| Operation placement | SF10, all 28 variants, Auto |
| Scheduler sensitivity | SF10, all 28 variants at each of 50/100/200; both traversal thresholds vary together |
| Hardware analysis | Bandwidth, BI11/18 placement and nsys/NCU profiles at SF10/30/100, SF10 operation distribution and four-query device utilization |
| Range ablation | SF10, BI2a/2b/11/15a/15b, range on/off |
| Range ingestion | SF10/30/100, three construction trials per scale |
| Scaling | SF1/3/10/30/100, BI10a/10b/17/19a/19b, Auto latency and GPU memory |
| Case study | SF1/3/10/30/100, BI11/18, CPU parallelism on/off, CPU/Auto/GPU; GPU memory at SF10/30/100 |


## Result layout

Individual benchmark outputs default to `results/benchmark`. Complete-suite outputs use the selected run directory with the following relative paths:

- `sf100/benchmark/output-sf100/<mode>/<query>/`: SF100 main measurements.
- `sf100/query.service.csv` and `sf100/query.end_to_end.csv`: SF100 latency summaries.
- `benchmark/output-sf10/<mode>/<query>/`: SF10 internal performance reference.
- `query.service.csv` and `query.end_to_end.csv`: SF10 latency summaries.
- `placement/` and `scheduler_sensitivity/`: operation placement and threshold sweeps.
- `range_compressor/` and `range_query.csv`: query-time range ablation.
- `scale/query.end_to_end.csv` and `scale/query.peak_gpu_mem.csv`: scaling latency and GPU memory.
- `case_study/` and `case_study_cpu_parallel.csv`: case-study measurements and summaries.
- `hardware/`: bandwidth, device utilization, placement, and kernel profiles.
- `ingestion/`: raw ingestion records and construction summaries.
- `range_memory.csv`: the SF10 range-storage report from this run's worker.

`timings.csv` records end-to-end GLAP-through-Neo4j latency. `timings-breakdown.csv` provides `end_to_end_ms` and `service_total_ms`.
