# GLAP

## Structure

- `glap_bi`: GLAP BI library and benchmark package. See [`glap_bi/README.md`](glap_bi/README.md).
- `tengraph_bi`: Independent TenGraph reimplementation and benchmark adapter. See [`tengraph_bi/README.md`](tengraph_bi/README.md).
- `ldbc_snb_bi`: Reference implementation of LDBC SNB BI queries. See [`ldbc_snb_bi/README.md`](https://github.com/ldbc/ldbc_snb_bi/blob/ad7282b26ef6f0f982dc932f40df65953fe360e5/README.md).

## Usage

Follow each package's README for dependencies, datasets, and configuration. Start each command block from the repository root.

- GLAP complete experiment suite:

```bash
cd glap_bi
bash scripts/run_experiments.sh --dry-run
bash scripts/run_experiments.sh
```

Start with the bridge stopped. The suite builds the binaries and manages service startup and shutdown. Individual experiments and result locations are documented in [`glap_bi/README.md`](glap_bi/README.md).

- TenGraph comparison at SF100:

```bash
cd tengraph_bi
bash scripts/start.sh
SF=100 bash scripts/benchmark.sh
bash scripts/stop.sh
```

Run the two systems' experiments sequentially because they share the Neo4j benchmark bridge.

## Programming Interface

GLAP expresses queries as sequences of physical operations (Traversal, Filter, Projection, Aggregate, GroupBy, and TopK). The scheduler assigns operations to the CPU or GPU. See the [BI query implementations](glap_bi/include/glap_bi/ldbc_bi/queries/) for complete examples and the [library headers](glap_bi/include/glap/) for operation interfaces.

Example (schematic):
```cpp
// Sketch: build a plan and let the dynamic scheduler place each step.
auto plan = OperationType::Traversal;
ScheduleInfo infos ={ /* Traversal info: size, type, complexity, runtime inputs, and optional preferred backend. */ };
Hybrid::DynamicScheduler scheduler(graph, plan, infos, {/* Optional index for a short fused pipeline. */});

// Decide the next scheduling unit.
auto unit = scheduler.decideNext();

auto srcFilter = [=] __host__ __device__ (auto src) { return /* ... */; };
auto dstFilter = [=] __host__ __device__ (auto dst) { return /* ... */; };
auto process = [=] __host__ __device__ (auto src, auto dst) { /* ... */ };

// Execute on the chosen backend.
if unit.backend == Backend::CPU {
    // CPU traversal path.
    CPU::TraversalEdges(
        EdgeCSR &edge, src_begin, src_end,
        srcFilter, dstFilter, process,
        dataset_size, Args &&...extra_args);
} else if unit.backend == Backend::GPU {
    // GPU traversal path (uses the pipeline context).
    GPU::TraversalEdges(
        // GPUPipelineContext instance passed here.
        DeviceEdgeCSR &edge, src_begin, src_num, edge_begin, edge_num,
        srcFilter, dstFilter, process, cudaStream_t stream = 0)
}
```
