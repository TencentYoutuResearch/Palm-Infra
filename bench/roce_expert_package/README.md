# Full-package RoCE expert benchmark

The Spark client and EPYC server use identical copies of an `expert_pair_v2` model. Verify the package digest when deploying a replica. The server maps all paired expert weights from its local file and registers their pages in one read-only MR. During connection setup it sends the package offsets, lengths and MR offsets for each layer. A single RC QP serves CPU or CUDA inference. Several prompts can reuse the same registration and connection.

## Reproduce the Spark / EPYC run

Run these commands at the repository root. The harness uses Ethernet MTU 9000, Spark device `rocep1s0f0` at 10.200.0.1 (port 1, GID 5), and EPYC device `rocep65s0f0` at 10.200.0.2 (port 1, GID 3). Set `ROCE_SSH_HOST` to the SSH destination for the EPYC control connection. Both hosts need libibverbs development headers. The runner uses NUMA node 4 for the server thread and sets the server process's memlock limit using sudo prlimit.

```sh
src=bench/roce_expert_package
work=$(mktemp -d)
cmake -S . -B build_cuda -DMOLLM_CUDA=ON -DMOLLM_ROCE=ON
sh "$src/build.sh" "$work"
remote=$(ssh "$ROCE_SSH_HOST" 'mktemp -d /tmp/mollm-full-model-XXXXXXXX')
echo "$remote" > "$work/remote"
scp third_party/nlohmann/json.hpp "$src/expert_model.h" "$src/probe_link.h" "$src/serve.cpp" "$ROCE_SSH_HOST:$remote/"
ssh "$ROCE_SSH_HOST" "cd '$remote' && g++ -std=c++17 -O2 serve.cpp -libverbs -o serve"
python3 "$src/run.py" "$work" "$pkg" "$remote_pkg" cuda "What is 37 plus 58?" "写一句描写冬日清晨的中文短句。"
```

Set `pkg` and `remote_pkg` to the two model file paths. To compare tokens with local O_DIRECT inference, run the following commands. The validation client also reads back the first and last 4 KiB of every registered layer interval.

```sh
python3 "$src/check_local.py" "$pkg" "$work/results"
python3 "$src/validate.py" "$work" "$pkg" "$remote_pkg" "$work/results"
```

## Recorded validation

The 123,744,957,700-byte package had SHA-256 `15a7cb1ae80e308ab019c075a73c239ef7432391aa4820ebb0b558c8aeb2d1b7` on both hosts. The server registered 68,325,396,480 bytes for the 68,325,212,160 bytes of weights across 48 layers and 24,576 experts. Both prompts generated eight tokens on each compute backend, with one RDMA READ per decode miss. Each session verified all 96 region edges. An initial connection hit a transport retry timeout and the jumbo probe saw transient packet loss before the successful runs. [Remote results](results/validation.csv) · [Local references](results/local-references.csv)

## Two requester paths

Pass `--paths 2` to use one RC QP on each Spark PCIe function. The second path uses Spark `roceP2p1s0f0`, GID 5, 10.200.0.5 and EPYC `rocep65s0f0`, GID 5, 10.200.0.6. Verify both addresses and the 9000-byte Ethernet MTU. The two responder QPs share one PD and one registered expert mapping. The client registers its existing cache pool with both local devices. Each paired expert miss issues two RDMA READs into disjoint halves of its final cache slot. Both completions make the expert ready. An odd byte goes to the first path.

With two paths, the engine uses its range read queue and one submitter. The logical window is the smaller of `--workers` and two (default two). Each QP has four READ credits and at most two half-expert reads outstanding. Cross-layer prefetch is disabled. With one path, the client uses the blocking transport. Build the matching responder before using the two-path mode. The optional continuous probe runs after decode, with two producers, three passes over deterministic random full-expert reads, and byte checks outside the timer. The active decode bandwidth uses the time union across paths.

```sh
MOLLM_CHECK_EXPERT_EDGES=1 MOLLM_ROCE_STREAM_PROBE=1 python3 "$src/run.py" \
    "$work" "$pkg" "$remote_pkg" cuda "Give me a short story" \
    --paths 2 --workers 2 --cache-mib 4096 --tokens 64 --repeat 3
```

For CUDA with a striped RoCE read queue, decode keeps the submitter runnable and polls for ready experts. The two threads can each occupy one logical CPU during decode. The submitter returns to blocking waits after generation. Pass `--no-expert-decode-poll` to `run.py` to use blocking waits throughout.

## Local NVMe and remote DRAM together

Pass `--dual-source` to the runner on Spark to enable local Linux O_DIRECT reads alongside the two remote QPs. In this mode the default split granularity is `half`. Use `--split-granularity whole`, `half`, or `eighth` to select the grid explicitly. Specifying a grid also enables dual-source mode. The default logical queue depth is ten and `--workers` overrides it.

The Spark/EPYC table uses the number of cache misses in the current layer to choose how much data to read from each source. It was calibrated for 2,780,160-byte paired experts. For example, the half grid sends two misses entirely over RoCE, sends half an expert to NVMe for three misses, and sends two whole experts to NVMe for ten misses. Each group of up to ten can contain one split expert. Both fragments write into the final cache slot. The slot becomes ready when both fragments complete. Page rounding keeps the local read aligned. Cross-layer prefetch is disabled.

The `dual_read` line reports effective bytes served by each source, actual NVMe direct bytes including padding, and the number of split experts. The `read_bw` active time covers outstanding logical expert reads, including their wait for a device slot. Each QP byte count covers its share of the remote payload. Compare TPS across modes with the same model, prompt, cache capacity and repeats.
