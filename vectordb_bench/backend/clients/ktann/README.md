# KTANN benchmark adapter

The adapter connects to a separately launched KTANN bridge over a Unix socket.
One bridge owns the Runtime and backend across VectorDBBench worker processes.
It supports full-load, single-tenant, IDs-only L2 and cosine cases, including
Cohere 1M numeric `id >= threshold` filters. `Performance768D1M1P` excludes 1%
of IDs; `Performance768D1M99P` excludes 99%. Label filters are unsupported.
Search options inherit KTANN defaults; `--leaf-beam` overrides the traversal
beam. Leaf Entry scans have no independent entry budget.

## Run

Build the bridge in the KTANN checkout:

```sh
cargo build --release -p ktann-benchmarks --bin ktann-vdbbench-bridge
# FoundationDB additionally requires --all-features and its native client/cluster.
target/release/ktann-vdbbench-bridge --backend rocksdb \
  --socket /tmp/ktann-bench.sock --database /tmp/ktann-bench-db \
  --report /tmp/ktann-bridge.json
```

In another terminal, from VectorDBBench with its dependencies installed:

```sh
pip install -e .
vectordbbench ktann --socket-path /tmp/ktann-bench.sock \
  --dataset-identity cohere-1m --case-type Performance768D1M \
  --load-concurrency 1 --insert-batch-size 50 --k 100 \
  --refinement-rounds 2 --refinement-memory-bytes 34359738368
```

Use a fresh bridge and dedicated backend location for each case. Stop it with
Ctrl-C after the run; shutdown removes the benchmark index and socket. For
protocol details and FoundationDB setup, see the
[KTANN benchmark documentation](https://github.com/Lloyd-Pottiger/ktann/blob/main/benchmarks/README.md#vectordbbench).

Canonical results are produced by VectorDBBench. Optional `--companion-dir DIR`
collects additional per-client timings; without it, client timing collection
and diagnostic file writes are disabled. Native bridge diagnostics are written
to its `--report` path.

## Tests

Build the bridge, then run from this checkout:

```sh
export KTANN_BRIDGE_BIN=/path/to/ktann/target/release/ktann-vdbbench-bridge
python -m unittest discover -s tests -p 'test_ktann_bridge.py' -v
KTANN_TEST_BACKEND=foundationdb python -m unittest discover \
  -s tests -p 'test_ktann_bridge.py' -v
```


Insert batches use binary float32 frames (at most 50 records), while control and
search requests remain JSON. Update this client and the bridge together; the
bridge rejects JSON inserts. Vectors are converted and checked once with NumPy;
unknown outcomes are never automatically replayed. Receipt writes segmented
canonical `InputSnapshot` frames (`seg-{i:08x}.bin`) and SHA-256 digests.
Optimize seals the snapshot, runs the sharded direct-emission Bulk Build
pipeline (construction, bounded halo refinement, direct serving KV emission,
and frozen slice validation), publishes the Active index atomically, and
reclaims the staged source segments and workspace. Zero refinement rounds
refresh centroids without moving records. The positive
`--refinement-memory-bytes` control sets `BulkWorkerOptions::memory_bytes`
(it is not a process RSS limit): ample budgets run the zero-disk resident path
(`in_memory_mode = true`), while tighter budgets automatically spill bounded
Coarse Shards to the temporary workspace directory. Budget or duplicate-ID
failures are terminal for the case; restart with adequate resources.

Bridge reports expose `bulk_build` fields including `in_memory_mode`,
`scratch_written_bytes`, `peak_scratch_bytes`, `plan_seconds`,
`ingest_seconds`, `construct_seconds`, `refine_seconds`, `emit_seconds`,
`prepare_load_seconds`, and `validate_publish_cleanup_seconds`. The bridge
defaults to a `64 GiB` scratch quota; `Performance768D10M` is accepted by the
CLI, but successful execution still requires sufficient RAM, disk, and scratch
capacity. Search is gated until publication completes.

Duplicate IDs fail at Optimize. Source snapshots are temporary and reclaimed
after publication or on normal shutdown; a crash may leave temporary files
behind.
