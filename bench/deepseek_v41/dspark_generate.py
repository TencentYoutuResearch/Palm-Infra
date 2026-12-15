"""Generate text or benchmark greedy DSpark on the native CUDA target."""

import argparse
from collections import deque
from contextlib import nullcontext, redirect_stdout
from functools import partial
import json
import math
import os
from pathlib import Path
import struct
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from reference_logits import V41TextCheckpoint, load_model


STATE = struct.Struct("<iiiiddQiQQQQQ")
BASELINE = struct.Struct("<dQQQQQ")
IO_METRICS = ("expert_misses", "expert_bytes", "transport_bytes", "direct_bytes", "buffered_bytes")


class Target:
    def __init__(self, executable, package, prompt, context, cache, expert_package, dspark_layers=(),
                 *, ssd_mxfp4_aio=False):
        read_fd, write_fd = os.pipe()
        extra = [str(expert_package)] if expert_package else []
        if dspark_layers:
            extra.append("--dspark-layers=" + ",".join(map(str, dspark_layers)))
        if ssd_mxfp4_aio:
            extra.append("--ssd-mxfp4-aio")
        try:
            self.process = subprocess.Popen(
                [str(executable.resolve()), str(package), str(prompt) if prompt is not None else "-", str(context),
                 str(cache), f"/proc/self/fd/{write_fd}",
                 *extra],
                stdin=subprocess.PIPE, stdout=sys.stderr, pass_fds=(write_fd,))
        except BaseException:
            os.close(read_fd)
            raise
        finally:
            os.close(write_fd)
        self.output = os.fdopen(read_fd, "rb")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.command("quit")
        else:
            self.process.terminate()
        self.process.stdin.close()
        self.output.close()
        code = self.process.wait()
        if code and kind is None:
            raise RuntimeError(f"native target exited with status {code}")

    def command(self, name, tokens=()):
        self.process.stdin.write((" ".join([name, *map(str, tokens)]) + "\n").encode("ascii"))
        self.process.stdin.flush()

    def read(self, size):
        data = self.output.read(size)
        if len(data) != size:
            raise RuntimeError(f"incomplete native target response, exit status {self.process.poll()}")
        return data

    def baseline(self, length):
        self.command("baseline", [length])
        ms, *io = BASELINE.unpack(self.read(BASELINE.size))
        ids = np.frombuffer(self.read(4 * length), dtype="<i4").tolist()
        return ids, ms, io

    def state(self, command, tokens=()):
        self.command(command, tokens)
        start, count, anchor, width, verify_ms, rollback_ms, checkpoint, restored_prefix, *io = STATE.unpack(self.read(STATE.size))
        if start < 0 or count < 1 or not 0 <= anchor < 129280 or width != 15360:
            raise RuntimeError("invalid DSpark target frame")
        state = np.frombuffer(self.read(count * width * 4), dtype="<f4").reshape(1, count, width).copy()
        return start, anchor, state, verify_ms, rollback_ms, checkpoint, bool(restored_prefix), io


def dispatch_draft_experts(layer, x, image_mask=None, *, official=None, model=None):
    shape = x.shape
    x = x.reshape(-1, layer.dim)
    weights, indices = layer.gate(x, None if image_mask is None else image_mask.flatten())
    routes = {}
    # Fetch the small routing table once. A device torch.where for each expert
    # would synchronize again to discover that expert's output shape.
    for row, experts in enumerate(indices.tolist()):
        for slot, expert in enumerate(experts):
            routes.setdefault(expert, []).append((row, slot))
    groups = sorted(routes.items())
    route_map = torch.tensor([route for _, group in groups for route in group],
                             dtype=torch.long, device="cpu").to(x.device)
    if official is not None and model.fuse_draft_gate_up and x.dtype == torch.bfloat16:
        if (getattr(model, "group_draft_projections", False) and x.size(0) <= 32 and x.size(1) % 128 == 0 and
                official.fp8_block_size == 32 and official.scale_dtype == torch.float8_e8m0fnu):
            from draft_moe_grouped import dispatch_grouped_experts
            return dispatch_grouped_experts(layer, official, model, x, weights, groups, route_map).view(shape)
        from draft_moe import dispatch_packed_experts
        return dispatch_packed_experts(layer, official, x, weights, groups, route_map).view(shape)
    output = torch.zeros_like(x, dtype=torch.float32)
    start = 0
    # Use the official expert-ID order for FP32 accumulation, including the
    # shared expert added last. Top-k never selects an expert twice in one row.
    for expert, group in groups:
        end = start + len(group)
        rows, slots = route_map[start:end].unbind(dim=1)
        output[rows] += layer.experts[expert](x[rows], weights[rows, slots, None])
        start = end
    output += layer.shared_experts(x)
    return output.type_as(x).view(shape)


class OfficialDraft:
    def __init__(self, model_dir, context, keep_experts, pack_gate_up=False, head_bf16=False, pack_upload=False,
                 markov_native=False, draft_graph=False):
        self.draft_graph_enabled = draft_graph
        self._draft_graph = None
        self.expert_cache = {} if keep_experts else None
        self.io = {"reads": 0, "bytes": 0, "read_ms": 0.0, "prepare_ms": 0.0}
        checkpoint = V41TextCheckpoint(model_dir)
        self.target_layers = checkpoint.config["dspark_target_layer_ids"]
        self.official, self.model, _ = load_model(checkpoint, context, "cuda", "tilelang",
                                                  enable_dspark=True, draft_only=True,
                                                  draft_experts=self.expert_cache,
                                                  pack_draft_gate_up=pack_gate_up, draft_head_bf16=head_bf16,
                                                  draft_io=self.io, pack_draft_upload=pack_upload,
                                                  draft_markov_native=markov_native)
        if draft_graph and (self.official.world_size != 1 or self.expert_cache is None or
                            not pack_gate_up or self.model.mtp[-1].temperature != 0 or
                            any(layer.attn.compress_ratio != 0 or not layer.ffn.draft_packed_gate_up
                                for layer in self.model.mtp)):
            raise ValueError("draft graph requires a single-device greedy draft with packed experts and window attention")
        if self.official.world_size == 1:
            for layer in self.model.mtp:
                layer.ffn.forward = partial(
                    dispatch_draft_experts, layer.ffn, model=self.model,
                    official=self.official if layer.ffn.draft_packed_gate_up else None)

    def seed(self, anchor, states):
        self.model.forward_spec(torch.tensor([anchor]), states, 0)

    def set_gate_up(self, mode):
        self.model.fuse_draft_gate_up = mode != "separate"
        self.model.group_draft_projections = mode == "grouped"

    def set_swiglu(self, mode):
        previous = getattr(self.model, "draft_swiglu", None)
        if mode == "fused":
            from draft_swiglu import routed_swiglu
            self.model.draft_swiglu = routed_swiglu
        else:
            self.model.draft_swiglu = None
        if self.model.draft_swiglu is not previous:
            self._draft_graph = None

    def append(self, states, start, *, include_last=False):
        # forward_spec ingests the last new target state. Earlier accepted rows
        # and rows from skipped rounds only need the draft's KV projections.
        rows = states if include_last else states[:, :-1]
        if rows.shape[1] == 0:
            return
        first = self.model.mtp[0]
        main_x = first.main_norm(first.main_proj(rows))
        count = main_x.size(1)
        for layer in self.model.mtp:
            attn = layer.attn
            main_kv = attn.kv_norm(attn.wkv(main_x))
            freq = attn.freqs_cis[start:start + count]
            self.official.apply_rotary_emb(main_kv[..., -attn.rope_head_dim:], freq)
            self.official.act_quant(main_kv, self.official.fp8_block_size,
                                    self.official.scale_fmt, self.official.scale_dtype, True)
            slots = torch.arange(start, start + count, device=main_kv.device) % attn.window_size
            attn.window_kv_cache[:1].index_copy_(1, slots, main_kv)

    def _graph_proposals(self, anchor, last_state, position):
        token = torch.tensor([anchor], dtype=torch.long, device=last_state.device)
        if self._draft_graph is None:
            from draft_cuda_graph import WholeDraftGraph

            # The first eager call prepares the experts used by this block.
            ids, _, confidence = self.model.forward_spec(token, last_state, position)
            self._draft_graph = WholeDraftGraph(self, token, last_state, position)
            return self.decode_proposals(ids, confidence)
        return self._draft_graph.propose(token, last_state, position)

    def graph_counts(self):
        graph = self._draft_graph
        return (graph.replays, graph.misses) if graph is not None else (0, 0)

    def propose(self, anchor, last_state, position):
        if self.draft_graph_enabled:
            return self._graph_proposals(anchor, last_state, position)[0]
        ids, _, _ = self.model.forward_spec(torch.tensor([anchor]), last_state, position)
        return ids[0, 1:].tolist()

    def propose_with_confidence(self, anchor, last_state, position, count=None):
        if self.draft_graph_enabled:
            ids, scores = self._graph_proposals(anchor, last_state, position)
            return ids[:count], scores[:count]
        if count is not None and count < self.model.mtp[-1].block_size:
            last = self.model.mtp[-1]
            input_ids, h, pre_mix = self.draft_backbone(anchor, last_state, position)
            features = last.hc_pre(h, pre_mix)
            anchor_embed = last.markov_head.embed(input_ids)
            return self.score_candidate_prefix(last, features, input_ids, anchor_embed, None, count)
        ids, _, confidence = self.model.forward_spec(torch.tensor([anchor]), last_state, position)
        return self.decode_proposals(ids, confidence)

    @staticmethod
    def decode_proposals(ids, confidence):
        candidates, scores = torch.stack((ids[0, 1:].float(), confidence[0])).tolist()
        return [int(id) for id in candidates], [score if math.isfinite(score) else None for score in scores]

    def draft_backbone(self, anchor, last_state, position):
        input_ids = torch.tensor([anchor])
        h, main_x = self.model.mtp[0].forward_embed(last_state, input_ids)
        pre_mix = self.official.make_identity_pre_mix(h, self.model.hc_mult)
        for layer in self.model.mtp:
            h, pre_mix = layer(h, position, pre_mix, main_x)
        return input_ids, h, pre_mix

    def propose_with_early_confidence(self, anchor, last_state, position, threshold, count=None):
        input_ids, h, pre_mix = self.draft_backbone(anchor, last_state, position)
        last = self.model.mtp[-1]
        features = last.hc_pre(h, pre_mix)
        anchor_embed = last.markov_head.embed(input_ids)
        # The first candidate's predecessor is already known. Keep the
        # confidence projection's full batch shape and inspect only row zero.
        markov = anchor_embed[:, None, :].expand(-1, features.shape[1], -1)
        first_score = last.confidence_head(features, markov)[0, 0].item()
        if not math.isfinite(first_score) or first_score < threshold:
            return [], [first_score if math.isfinite(first_score) else None]
        if count is not None:
            return self.score_candidate_prefix(last, features, input_ids, anchor_embed, first_score, count)
        ids, _, confidence = last.forward_head(h, pre_mix, input_ids)
        return self.decode_proposals(ids, confidence)

    def score_candidate_prefix(self, last, features, anchor, anchor_embed, first_score, count):
        # Keep the original vocabulary and confidence GEMM shapes. The causal
        # Markov chain can stop once all candidates needed by the caller exist.
        logits = last.head(last.norm(features), full_logits=True)
        ids = [anchor]
        embeddings = [anchor_embed]
        for row in range(count):
            embed = embeddings[row]
            logits[:, row].add_(last.markov_head.head(embed, full_logits=True))
            ids.append(self.official.sample(logits[:, row], last.temperature))
            if row + 1 < count:
                embeddings.append(last.markov_head.embed(ids[-1]))
        if count == 1 and first_score is not None:
            return ids[-1].tolist(), [first_score]
        embeddings.extend([anchor_embed] * (features.shape[1] - count))
        confidence = last.confidence_head(features, torch.stack(embeddings, dim=1))
        return self.decode_proposals(torch.stack(ids, dim=1), confidence[:, :count])

    def propose_prefix(self, anchor, last_state, position, count, check=False):
        input_ids, h, pre_mix = self.draft_backbone(anchor, last_state, position)
        last = self.model.mtp[-1]
        # Keep the fixed block through the bidirectional attention. Only the
        # output projection and the left-to-right Markov chain can stop early.
        features = last.hc_pre(h, pre_mix)[:, :count]
        logits = last.head(last.norm(features), full_logits=True)
        previous = input_ids
        outputs = []
        for row in range(count):
            bias, _ = last.markov_head(previous)
            previous = (logits[:, row] + bias).argmax(dim=-1)
            outputs.append(previous)
        proposals = torch.stack(outputs, dim=1)[0].tolist()
        if check:
            full_ids, _, _ = last.forward_head(h, pre_mix, input_ids)
            if proposals != full_ids[0, 1:count + 1].tolist():
                raise RuntimeError("shortened draft head diverged from the official candidates")
        return proposals


VERIFY_COMMANDS = {
    "serial": "verify", "serial-host": "verify-serial-host", "batch": "verify-batch", "batch-prefix": "verify-batch-prefix",
    "batch-moe": "verify-batch-moe", "batch-router": "verify-batch-router",
    "batch-experts": "verify-batch-experts",
    "batch-experts-ready": "verify-batch-experts-ready",
    "batch-layer-ready": "verify-batch-layer-ready",
}


class VerifyWidthPolicy:
    """Price verified prefixes using only tokens committed in this request."""

    def __init__(self, limit):
        self.limit = limit
        self.observations = deque(maxlen=8)
        self.pending = deque()
        self.costs = {width: deque(maxlen=3) for width in range(1, limit + 1)}
        self.draft_cost = deque(maxlen=5)
        self.recent_miss = False

    def choose(self, available):
        limit = min(self.limit, available)
        if limit < self.limit:
            return limit
        prices = {width: median(samples) for width, samples in self.costs.items() if samples}
        unpriced = [width for width in range(limit, 0, -1) if width not in prices]
        if unpriced:
            return unpriced[0]
        draft_cost = median(self.draft_cost)

        def throughput(width, target):
            gain = 1.0
            for depth in range(1, width + 1):
                observed = [matched >= depth for count, matched in self.observations if count >= depth]
                gain += (sum(observed) + 0.5) / (len(observed) + 1)
            return gain / (draft_cost + target)

        return max(prices, key=lambda width: throughput(width, prices[width]))

    def observe(self, item, generated):
        width = item["proposed"]
        if not width:
            return
        # The most recent round classifies the preceding latency regime.
        # On an I/O transition refresh prices without discarding text evidence.
        miss = item["target_expert_misses"] > 0
        if miss != self.recent_miss:
            for samples in self.costs.values():
                samples.clear()
            self.recent_miss = miss
        self.costs[width].append(item["verify_ms"] + item["rollback_ms"])
        self.draft_cost.append(item["draft_ms"])
        self.pending.append(item)
        while self.pending:
            sample = self.pending[0]
            offset = sample["proposal_offset"]
            drafted = sample["drafted_ids"]
            committed = generated[offset:offset + len(drafted)]
            matched = prefix_matches(drafted, committed)
            if matched == len(committed) < len(drafted):
                break
            self.observations.append((len(drafted), matched))
            self.pending.popleft()


def confidence_probability(logit):
    if logit is None or not math.isfinite(logit):
        return 0.0
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    value = math.exp(logit)
    return value / (1 + value)


class ConfidenceCostPolicy:
    """Price draft prefixes from target compute and the recent cost of unused rows."""

    def __init__(self, maximum):
        self.maximum = maximum
        self.warm_anchor = deque(maxlen=7)
        self.extra_row = deque(maxlen=5)

    # Initial relative cost from the GB10 fixed-checkpoint width sweep.
    row_cost_fraction = 0.30

    def anchor_ms(self):
        # Initial GB10 price from the fixed-checkpoint width sweep. Hot samples
        # replace this scale during the request.
        return median(self.warm_anchor) if self.warm_anchor else 60.0

    def choose(self, scores, draft_ms):
        anchor = self.anchor_ms()
        extra = median(self.extra_row) if self.extra_row else 0.0
        width = 0
        keep = 0.0
        survival = 1.0
        fixed_ms = max(0.0, draft_ms)
        best = 1.0 / (fixed_ms + anchor)
        for n, score in enumerate(scores[:self.maximum], start=1):
            survival *= confidence_probability(score)
            keep += survival
            verify_ms = anchor * (1 + self.row_cost_fraction * n) + extra * (n - keep)
            rate = (1 + keep) / (fixed_ms + verify_ms)
            if rate >= best:
                width, best = n, rate
        return width

    def observe(self, step):
        asked = step["proposed"]
        rejected = asked - step["accepted"]
        target_ms = step["verify_ms"] + step["rollback_ms"]
        read = step["target_direct_bytes"] + step["target_buffered_bytes"]
        if not read:
            self.warm_anchor.append(target_ms / (1 + self.row_cost_fraction * asked))
        if rejected > 0:
            compute_ms = self.anchor_ms() * (1 + self.row_cost_fraction * asked)
            self.extra_row.append(max(0.0, target_ms - compute_ms) / rejected if read else 0.0)


class DraftCostPolicy:
    """Choose between a full draft and target-only decode using cost per committed token."""

    def __init__(self):
        self.costs = {False: deque(maxlen=5), True: deque(maxlen=5)}
        self.last_sample = {False: None, True: None}
        self.draft_probes_remaining = 3

    def choose(self, position):
        # One rejected block is a weak acceptance estimate. Sample consecutive
        # blocks at entry and when revisiting drafting after a run of skips.
        if self.draft_probes_remaining:
            return True
        last_single = self.last_sample[False]
        if last_single is None or position - last_single >= 12:
            return False
        if position - self.last_sample[True] >= 12:
            self.draft_probes_remaining = 2
            return True

        def cost_per_token(draft):
            elapsed, committed = zip(*self.costs[draft], strict=True)
            return sum(elapsed) / sum(committed)

        return cost_per_token(True) < cost_per_token(False)

    def observe(self, drafted, position, elapsed_ms, committed):
        self.costs[drafted].append((elapsed_ms, committed))
        self.last_sample[drafted] = position
        if drafted and self.draft_probes_remaining:
            self.draft_probes_remaining -= 1


def prefix_matches(drafted, committed):
    for index, (proposal, token) in enumerate(zip(drafted, committed)):
        if proposal != token:
            return index
    return min(len(drafted), len(committed))


def reusable_draft_suffix(proposals, scores, committed, cutoff):
    length = len(committed)
    if length >= len(proposals) or prefix_matches(proposals, committed) != length:
        return [], []
    if cutoff is not None and (length >= len(scores) or scores[length] is None or scores[length] < cutoff):
        return [], []
    return proposals[length:], scores[length:]


def exercise_rollback(target, expected, verification):
    command = VERIFY_COMMANDS["batch" if verification in ("serial", "serial-host") else verification]
    _, first, prompt_state, *_ = target.state("seed")
    position = prompt_state.shape[1]
    wrong = (expected[1] + 1) % 129280
    start, next_id, kept, _, rollback_ms, _, restored_prefix, _ = target.state(command, [first, wrong])
    if start != position or kept.shape[1] != 1 or next_id != expected[1] or rollback_ms <= 0:
        raise RuntimeError("forced rejection did not restore the greedy target state")
    prefix_modes = ("batch-prefix", "batch-moe", "batch-router", "batch-experts", "batch-experts-ready", "batch-layer-ready")
    if verification in prefix_modes and not restored_prefix:
        raise RuntimeError("forced rejection did not exercise recorded prefix restoration")
    start, next_id, kept, *_ = target.state(command, expected[1:3])
    if start != position + 1 or kept.shape[1] != 2 or next_id != expected[3]:
        raise RuntimeError("full acceptance after forced rejection differs from baseline")
    print(json.dumps({"forced_rollback": True, "position": position,
                      "rollback_ms": rollback_ms, "restored_prefix": restored_prefix}), flush=True)


def run_generation(args, target, draft, expected, width, verify_width, verification, proposal_head,
                   check_prefix_head=False, verify_policy="fixed", stop_token=None, emit=None,
                   prompt=None, max_tokens=None, record_confidence=False, confidence_logit=None,
                   early_confidence_head=False, confidence_head="full", draft_suffix="off"):
    if early_confidence_head:
        confidence_head = "early"
    request_start = time.perf_counter()
    limit = args.tokens if max_tokens is None else max_tokens
    start, anchor, raw_state, *_ = target.state("seed", prompt or ())
    seed_ms = (time.perf_counter() - request_start) * 1000
    if start != 0 or (expected is not None and anchor != expected[0]):
        raise RuntimeError("invalid DSpark seed")
    generated = [anchor]
    if emit:
        emit(generated)
    if limit > 1 and anchor != stop_token:
        state = torch.from_numpy(raw_state).to(device="cuda", dtype=torch.bfloat16)
        draft.seed(anchor, state)
        torch.cuda.synchronize()
    draft_experts_before = len(draft.expert_cache) if draft.expert_cache is not None else None
    draft_io_before = draft.io.copy()
    graph_before = draft.graph_counts() if draft.draft_graph_enabled else None
    rounds = []
    policy = VerifyWidthPolicy(verify_width) if verify_policy == "adaptive" else None
    draft_policy = DraftCostPolicy() if verify_policy == "cost" else None
    price_policy = ConfidenceCostPolicy(verify_width) if verify_policy == "confidence-cost" else None
    deferred_draft_states = []
    retained, retained_scores = [], []
    begin = time.perf_counter()
    command = VERIFY_COMMANDS[verification]
    while len(generated) < limit and generated[-1] != stop_token:
        position = start + state.size(1)
        count = min(width, limit - len(generated) - 1)
        probe = count == width
        skip_draft = bool(count and draft_policy and not draft_policy.choose(position))
        if skip_draft:
            count = 0
        reused_suffix = bool(count and retained)
        draft_start = time.perf_counter()
        catchup_rows = sum(rows.size(1) for rows in deferred_draft_states) if count and not reused_suffix else 0
        if catchup_rows:
            draft.append(torch.cat(deferred_draft_states, dim=1),
                         position - 1 - catchup_rows, include_last=True)
            deferred_draft_states.clear()
        scores = []
        skipped_head = False
        if reused_suffix:
            proposals, scores = retained[:count], retained_scores[:count]
        elif count and proposal_head == "prefix":
            proposals = draft.propose_prefix(anchor, state[:, -1:], position - 1, count, check_prefix_head)
        elif count and confidence_head != "full":
            proposals, scores = draft.propose_with_early_confidence(
                anchor, state[:, -1:], position - 1, confidence_logit,
                count if confidence_head == "early-prefix" else None)
            skipped_head = not proposals
            proposals, scores = proposals[:count], scores[:count]
        elif count and (record_confidence or confidence_logit is not None or price_policy):
            proposals, scores = draft.propose_with_confidence(anchor, state[:, -1:], position - 1, count)
            proposals, scores = proposals[:count], scores[:count]
        else:
            proposals = draft.propose(anchor, state[:, -1:], position - 1)[:count] if count else []
        draft_ms = (time.perf_counter() - draft_start) * 1000
        verified = policy.choose(len(proposals)) if policy else verify_width
        if price_policy:
            verified = price_policy.choose(scores[:len(proposals)], draft_ms)
        if confidence_logit is not None:
            for depth, score in enumerate(scores[:verified]):
                if score is None or score < confidence_logit:
                    verified = depth
                    break
        candidates = proposals[:verified]
        if stop_token in candidates:
            candidates = candidates[:candidates.index(stop_token) + 1]
        proposal_offset = len(generated)
        start, next_anchor, raw_state, verify_ms, rollback_ms, checkpoint, restored_prefix, io = target.state(
            command, [anchor, *candidates])
        if start != position or not 1 <= raw_state.shape[1] <= len(candidates) + 1:
            raise RuntimeError("native target committed an invalid prefix")
        committed = raw_state.shape[1]
        new_ids = [*candidates[:committed - 1], next_anchor]
        if stop_token in new_ids:
            new_ids = new_ids[:new_ids.index(stop_token) + 1]
        generated.extend(new_ids)
        if emit:
            emit(new_ids)
        if draft_suffix == "reuse":
            # The last committed token is the next anchor. It also has to
            # match before the old predictions can describe the new prefix.
            retained, retained_scores = reusable_draft_suffix(proposals, scores, new_ids, confidence_logit)
        if len(generated) < limit and generated[-1] != stop_token:
            defer = skip_draft or reused_suffix
            if defer:
                deferred_draft_states.append(state[:, -1:])
            state = torch.from_numpy(raw_state).to(device="cuda", dtype=torch.bfloat16)
            if defer:
                if committed > 1:
                    deferred_draft_states.append(state[:, :-1])
            else:
                draft.append(state, start)
        round_result = {"position": position, "proposed": len(candidates), "accepted": committed - 1,
                        "proposal_offset": proposal_offset, "drafted_ids": proposals,
                        "draft_ms": draft_ms, "verify_ms": verify_ms, "rollback_ms": rollback_ms,
                        "checkpoint_bytes": checkpoint, "restored_prefix": restored_prefix,
                        **{f"target_{key}": value for key, value in zip(IO_METRICS, io, strict=True)}}
        if record_confidence or confidence_logit is not None or price_policy:
            round_result["draft_confidence_logits"] = scores
        if confidence_head != "full":
            round_result["skipped_draft_head"] = skipped_head
        if draft_suffix == "reuse":
            round_result["reused_draft_suffix"] = reused_suffix
            round_result["draft_catchup_rows"] = catchup_rows
        rounds.append(round_result)
        if price_policy:
            price_policy.observe(round_result)
        if policy and not reused_suffix:
            policy.observe(round_result, generated)
        if draft_policy:
            round_result["skipped_draft"] = skip_draft
            round_result["draft_catchup_rows"] = catchup_rows
            round_result["round_ms"] = (time.perf_counter() - draft_start) * 1000
            if probe and not reused_suffix:
                draft_policy.observe(not skip_draft, position, round_result["round_ms"], len(new_ids))
        anchor = next_anchor
    elapsed_ms = (time.perf_counter() - begin) * 1000
    for item in rounds:
        offset = item["proposal_offset"]
        item["matched_draft_prefix"] = prefix_matches(item["drafted_ids"], generated[offset:])
    summary = {"width": width, "verify_width": verify_width, "verification": verification,
               "proposal_head": proposal_head, "verify_policy": verify_policy, "confidence_logit": confidence_logit,
               "confidence_head": confidence_head,
               "draft_suffix": draft_suffix,
               "reused_draft_rounds": sum(row.get("reused_draft_suffix", False) for row in rounds),
               "skipped_draft_heads": sum(row.get("skipped_draft_head", False) for row in rounds),
               "skipped_draft_rounds": sum(row.get("skipped_draft", False) for row in rounds),
               "generated": generated, "stop_reason": "eos" if generated[-1] == stop_token else "length",
               "draft_expert_weight_loads": (len(draft.expert_cache) - draft_experts_before
                                             if draft_experts_before is not None else None),
               "seed_ms": seed_ms, "request_ms": (time.perf_counter() - request_start) * 1000,
               "speculative_ms": elapsed_ms, "rounds": rounds,
               "speculative_tps": 1000 * (len(generated) - 1) / elapsed_ms}
    if graph_before is not None:
        replays, misses = draft.graph_counts()
        summary["draft_graph_replays"] = replays - graph_before[0]
        summary["draft_graph_misses"] = misses - graph_before[1]
    summary.update({f"draft_expert_{key}": value - draft_io_before[key] for key, value in draft.io.items()})
    for key in ("draft_ms", "verify_ms", "rollback_ms", "restored_prefix",
                *(f"target_{metric}" for metric in IO_METRICS)):
        summary[key] = sum(round_result[key] for round_result in rounds)
    return summary


def write_output(destination, value):
    pending = destination.with_name(destination.name + ".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(destination)


def encode_prompt(text, tokenizer, config):
    ids = tokenizer.encode(text).ids
    if len(ids) == 1:
        ids.insert(0, config["bos_token_id"])
    return ids


def validate_request(ids, limit, context, vocab_size):
    if type(limit) is not int or limit < 1:
        raise ValueError("max_tokens must be a positive integer")
    if not isinstance(ids, list) or any(type(id) is not int or not 0 <= id < vocab_size for id in ids):
        raise ValueError("token_ids must be integers in the checkpoint vocabulary")
    if len(ids) < 2 or len(ids) + limit > context:
        raise ValueError("generation requires at least two prompt tokens and enough context for the completion")


def text_draft(args):
    gate_up = (args.draft_gate_up or ["separate"])[0]
    draft = OfficialDraft(args.checkpoint, args.context, True,
                          pack_gate_up=gate_up != "separate",
                          head_bf16=args.draft_head == "bf16", pack_upload=args.pack_draft_upload,
                          markov_native=args.draft_markov == "native", draft_graph=args.draft_graph)
    draft.set_gate_up(gate_up)
    draft.set_swiglu((args.draft_swiglu or ["torch"])[0])
    return draft


def complete_text(args, target, draft, eos, *, prompt=None, max_tokens=None, emit=None):
    width = (args.width or [5])[0]
    return run_generation(args, target, draft, None, width, (args.verify_width or [width])[0],
                          (args.verification or ["batch-experts"])[0],
                          (args.proposal_head or ["official"])[0],
                          verify_policy=(args.verify_policy or ["fixed"])[0],
                          stop_token=eos, prompt=prompt, max_tokens=max_tokens, emit=emit,
                          record_confidence=args.record_confidence,
                          confidence_logit=(args.confidence_logit or [None])[0],
                          confidence_head=(args.confidence_head or ["full"])[0],
                          draft_suffix=(args.draft_suffix or ["off"])[0])


@torch.inference_mode()
def generate_text(args, tokenizer, config, output):
    from tokenizers.decoders import DecodeStream

    eos = config["eos_token_id"]
    decoder = DecodeStream(skip_special_tokens=True)
    fragments = []

    def emit(tokens):
        for token in tokens:
            if token != eos:
                fragment = decoder.step(tokenizer, token)
                if fragment:
                    fragments.append(fragment)
                    print(fragment, file=output, end="", flush=True)

    draft = text_draft(args)
    with Target(args.target_executable, args.package, args.prompt, args.context, args.cache_gib,
                args.expert_package, draft.target_layers, ssd_mxfp4_aio=args.ssd_mxfp4_aio) as target:
        summary = complete_text(args, target, draft, eos, emit=emit)
    streamed = "".join(fragments)
    decoded = tokenizer.decode(summary["generated"], skip_special_tokens=True)
    if not decoded.startswith(streamed):
        raise RuntimeError("incremental text decoding changed the committed prefix")
    output.write(decoded[len(streamed):])
    output.write("\n")
    output.flush()
    if args.output:
        write_output(args.output, summary)


@torch.inference_mode()
def generate_requests(args, tokenizer, config, source, output):
    eos = config["eos_token_id"]
    vocab_size = tokenizer.get_vocab_size()
    draft = text_draft(args)
    with Target(args.target_executable, args.package, None, args.context, args.cache_gib,
                args.expert_package, draft.target_layers, ssd_mxfp4_aio=args.ssd_mxfp4_aio) as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                if not isinstance(request, dict) or ("prompt" in request) == ("token_ids" in request):
                    raise ValueError("provide one prompt string or token_ids")
                if "prompt" in request and not isinstance(request["prompt"], str):
                    raise ValueError("prompt must be a string")
                ids = encode_prompt(request["prompt"], tokenizer, config) if "prompt" in request else request["token_ids"]
                limit = request.get("max_tokens", args.tokens)
                validate_request(ids, limit, args.context, vocab_size)
            except ValueError as error:
                print(json.dumps({"line": line_number, "error": str(error)}), file=output, flush=True)
                continue
            summary = complete_text(args, target, draft, eos, prompt=ids, max_tokens=limit)
            print(json.dumps({"line": line_number,
                              "text": tokenizer.decode(summary["generated"], skip_special_tokens=True),
                              **summary}, ensure_ascii=False), file=output, flush=True)


@torch.inference_mode()
def generate(args):
    gate_up_modes = args.draft_gate_up or ["separate"]
    draft = OfficialDraft(args.checkpoint, args.context, args.keep_draft_experts,
                          pack_gate_up=any(mode != "separate" for mode in gate_up_modes),
                          head_bf16=args.draft_head == "bf16",
                          pack_upload=args.pack_draft_upload, markov_native=args.draft_markov == "native",
                          draft_graph=args.draft_graph)
    summaries = []
    with Target(args.target_executable, args.package, args.prompt, args.context, args.cache_gib,
                args.expert_package, draft.target_layers, ssd_mxfp4_aio=args.ssd_mxfp4_aio) as target:
        expected = None
        for _ in range(args.warmup):
            expected, *_ = target.baseline(args.tokens)
        configs = [(width, verify_width, verification, gate_up, proposal_head) for width in (args.width or [5])
                   for verify_width in (args.verify_width or [width])
                   for verification in (args.verification or ["serial"]) for gate_up in gate_up_modes
                   for proposal_head in (args.proposal_head or ["official"])]
        if args.check_prefix_head:
            if expected is None:
                expected, *_ = target.baseline(args.tokens)
            for width, verify_width, verification, gate_up, proposal_head in configs:
                if proposal_head != "prefix":
                    continue
                draft.set_gate_up(gate_up)
                checked = run_generation(args, target, draft, expected, width, verify_width,
                                         verification, proposal_head, check_prefix_head=True)
                if checked["generated"] != expected:
                    raise RuntimeError("shortened draft head check changed the greedy target output")
                print(json.dumps({"prefix_head_check": True, "width": width, "verify_width": verify_width,
                                  "rounds": len(checked["rounds"])}), flush=True)
        trials = [(config, policy, cutoff, swiglu, confidence_head, draft_suffix) for config in configs
                  for policy in (args.verify_policy or ["fixed"])
                  for cutoff in (args.confidence_logit or [None])
                  for swiglu in (args.draft_swiglu or ["torch"])
                  for confidence_head in (args.confidence_head or ["full"])
                  for draft_suffix in (args.draft_suffix or ["off"])]
        for run, (config, policy, cutoff, swiglu, confidence_head, draft_suffix) in enumerate(trials * args.repeat):
            width, verify_width, verification, gate_up, proposal_head = config
            draft.set_gate_up(gate_up)
            draft.set_swiglu(swiglu)
            speculative_first = args.alternate_order and (run // len(trials)) % 2 == 1
            if speculative_first:
                summary = run_generation(args, target, draft, expected, width, verify_width,
                                         verification, proposal_head, verify_policy=policy,
                                         record_confidence=args.record_confidence, confidence_logit=cutoff,
                                         confidence_head=confidence_head, draft_suffix=draft_suffix)
                baseline = target.baseline(args.tokens)
            else:
                baseline = target.baseline(args.tokens)
                if run == 0 and args.exercise_rollback:
                    exercise_rollback(target, baseline[0], verification)
                summary = run_generation(args, target, draft, baseline[0], width, verify_width,
                                         verification, proposal_head, verify_policy=policy,
                                         record_confidence=args.record_confidence, confidence_logit=cutoff,
                                         confidence_head=confidence_head, draft_suffix=draft_suffix)
            expected, baseline_ms, baseline_io = baseline
            summary.update(baseline=expected, greedy_match=summary["generated"] == expected,
                           baseline_ms=baseline_ms, baseline_tps=1000 * (len(expected) - 1) / baseline_ms,
                           speculative_first=speculative_first)
            summary.update({f"baseline_{key}": value for key, value in zip(IO_METRICS, baseline_io, strict=True)})
            summary["draft_gate_up"] = gate_up
            summary["draft_swiglu"] = swiglu
            summary["draft_head"] = args.draft_head
            summary["draft_markov"] = "native" if draft.model.draft_markov_native else "official"
            summary["draft_markov_weight_bytes"] = draft.model.mtp[-1].markov_head.head.weight.nbytes
            summary["pack_draft_upload"] = args.pack_draft_upload
            summary["draft_head_weight_bytes"] = draft.model.head.weight.nbytes
            summaries.append(summary)
            for round_result in summary["rounds"]:
                print(json.dumps(round_result))
            print(json.dumps({"run": run + 1, **{k: v for k, v in summary.items() if k != "rounds"}}),
                  flush=True)
            if args.output:
                output = summaries[0] if len(trials) * args.repeat == 1 else {"runs": summaries}
                write_output(args.output, output)
            generated, expected = summary["generated"], summary["baseline"]
            if generated != expected:
                mismatch = next(i for i, (a, b) in enumerate(zip(generated, expected, strict=True)) if a != b)
                raise RuntimeError(f"greedy mismatch at offset {mismatch}: {generated[mismatch]} != {expected[mismatch]}")


def parse_confidence_logit(value):
    if value == "off":
        return None
    score = float(value)
    if not math.isfinite(score):
        raise argparse.ArgumentTypeError("expected a finite confidence logit or off")
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target_executable", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt", type=Path, nargs="?", help="space-separated token IDs")
    parser.add_argument("--text", help="raw completion prompt; enables text generation")
    parser.add_argument("--requests", type=Path, help="sequential JSONL completion requests; use - for stdin")
    parser.add_argument("--generate-only", action="store_true", help="stream a completion without benchmarking")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--cache-gib", type=int, default=60)
    parser.add_argument("--ssd-mxfp4-aio", action="store_true",
                        help="use Linux native AIO for MXFP4 reads into CUDA mapped host memory")
    parser.add_argument("--expert-package", type=Path,
                        help="direct-read expert source with the same absolute weight offsets")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--width", type=int, choices=range(1, 6), action="append",
                        help="maximum retained draft candidates (the official head still runs its fixed block)")
    parser.add_argument("--verify-width", type=int, choices=range(1, 6), action="append",
                        help="maximum candidates sent to the target (default: match draft width)")
    parser.add_argument("--verify-policy", choices=("fixed", "adaptive", "cost", "confidence-cost"), action="append",
                        help="verification width policy, including confidence and measured target cost")
    parser.add_argument("--record-confidence", action="store_true",
                        help="record the official draft's raw confidence logits per candidate")
    parser.add_argument("--confidence-logit", type=parse_confidence_logit, action="append",
                        help="stop target verification at the first candidate below this logit (default: off)")
    parser.add_argument("--early-confidence-head", action="store_true",
                        help="skip the draft vocabulary projection when the first candidate fails the confidence cutoff")
    parser.add_argument("--confidence-head", choices=("full", "early", "early-prefix"), action="append",
                        help="draft confidence strategy, repeat to compare (default full)")
    parser.add_argument("--draft-suffix", choices=("off", "reuse"), action="append",
                        help="reuse still-aligned draft candidates, repeat to compare (default off)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1,
                        help="repeat baseline and speculation in the same processes")
    parser.add_argument("--alternate-order", action="store_true",
                        help="run speculation first in every other pair")
    parser.add_argument("--verification", choices=VERIFY_COMMANDS, action="append",
                        help="verification mode, repeat to compare modes (default serial). "
                             "Experimental batch-layer-ready groups ready MXFP4 experts across "
                             "tokens in one CUDA verification layer when packed scales are enabled.")
    parser.add_argument("--exercise-rollback", action="store_true",
                        help="verify one forced rejection and full acceptance before generation")
    parser.add_argument("--draft-graph", action="store_true",
                        help="replay the whole greedy draft on CUDA with eager fallback on expert misses")
    parser.add_argument("--keep-draft-experts", action="store_true")
    parser.add_argument("--draft-gate-up", choices=("separate", "fused", "grouped"), action="append",
                        help="draft expert projections: separate, packed per expert, or grouped across experts")
    parser.add_argument("--draft-swiglu", choices=("torch", "fused"), action="append",
                        help="draft expert SwiGLU implementation, repeat to compare (default torch)")
    parser.add_argument("--draft-head", choices=("official", "bf16"), default="official",
                        help="shared draft vocabulary projection (both produce FP32 logits)")
    parser.add_argument("--draft-markov", choices=("official", "native"), default="official",
                        help="use native BF16 checkpoint storage with the reference FP32 Markov reduction")
    parser.add_argument("--pack-draft-upload", action="store_true",
                        help="upload each retained gate/up/down expert in one transfer")
    parser.add_argument("--proposal-head", choices=("official", "prefix"), action="append",
                        help="score all official rows or only the retained draft prefix (default: official)")
    parser.add_argument("--check-prefix-head", action="store_true",
                        help="compare shortened head candidates against the official head before timing")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.generate_only = args.generate_only or args.text is not None or args.requests is not None
    if sum(source is not None for source in (args.prompt, args.text, args.requests)) != 1:
        parser.error("provide one token prompt file, --text, or --requests")
    if args.tokens < (1 if args.generate_only else 2) or args.warmup < 0 or args.repeat < 1 or args.context < 4 or args.cache_gib < 1:
        parser.error("invalid generation, warmup, context, or cache size")
    if args.exercise_rollback and args.tokens < 4:
        parser.error("rollback exercise requires at least four generated tokens")
    if args.verify_width and max(args.verify_width) > min(args.width or [5]):
        parser.error("verification width cannot exceed the retained draft width")
    uses_confidence = (args.record_confidence or "confidence-cost" in (args.verify_policy or []) or
                       any(score is not None for score in (args.confidence_logit or [])))
    if uses_confidence and "prefix" in (args.proposal_head or []):
        parser.error("draft confidence requires the official proposal head")
    if args.early_confidence_head:
        if args.confidence_head:
            parser.error("choose either --early-confidence-head or --confidence-head")
        args.confidence_head = ["early"]
    if (any(mode != "full" for mode in args.confidence_head or []) and
            (not args.confidence_logit or None in args.confidence_logit)):
        parser.error("early confidence requires a finite --confidence-logit")
    if args.check_prefix_head and "prefix" not in (args.proposal_head or []):
        parser.error("--check-prefix-head requires --proposal-head prefix")
    if args.draft_graph:
        if (any(mode != "official" for mode in args.proposal_head or []) or
                any(mode != "full" for mode in args.confidence_head or [])):
            parser.error("--draft-graph requires the official proposal head and full confidence")
        if args.draft_gate_up and any(mode != "grouped" for mode in args.draft_gate_up):
            parser.error("--draft-graph requires grouped draft projections")
        args.draft_gate_up = args.draft_gate_up or ["grouped"]
        args.keep_draft_experts = True
    packed_gate_up = any(mode != "separate" for mode in args.draft_gate_up or [])
    if packed_gate_up and not (args.keep_draft_experts or args.generate_only):
        parser.error("packed draft projections require keeping the joined expert weights")
    if args.pack_draft_upload and not packed_gate_up:
        parser.error("packing the draft upload requires --draft-gate-up fused or grouped")
    torch.set_num_threads(12)
    if args.generate_only:
        if (args.repeat != 1 or args.exercise_rollback or args.check_prefix_head or args.alternate_order or
                any(len(options or []) > 1 for options in
                    (args.width, args.verify_width, args.verification, args.draft_gate_up, args.draft_swiglu,
                     args.proposal_head, args.verify_policy, args.confidence_logit, args.confidence_head,
                     args.draft_suffix))):
            parser.error("text generation takes one configuration without benchmark checks")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        config = json.loads((args.checkpoint / "config.json").read_text())
        output = sys.stdout
        if args.requests is not None:
            if args.output:
                parser.error("JSONL responses are written to stdout in request mode")
            requests = args.requests.open() if str(args.requests) != "-" else nullcontext(sys.stdin)
            with requests as source, redirect_stdout(sys.stderr):
                generate_requests(args, tokenizer, config, source, output)
            sys.exit(0)
        if args.text is not None:
            ids = encode_prompt(args.text, tokenizer, config)
        else:
            try:
                ids = [int(token) for token in args.prompt.read_text().split()]
            except ValueError:
                parser.error("the prompt file must contain space-separated token IDs")
        try:
            validate_request(ids, args.tokens, args.context, tokenizer.get_vocab_size())
        except ValueError as error:
            parser.error(str(error))
        with tempfile.TemporaryDirectory(prefix="mollm-dspark-") as directory:
            args.prompt = Path(directory) / "prompt.txt"
            args.prompt.write_text(" ".join(map(str, ids)) + "\n")
            with redirect_stdout(sys.stderr):
                generate_text(args, tokenizer, config, output)
    else:
        if len(args.prompt.read_text().split()) + args.tokens > args.context:
            parser.error("prompt and generation exceed the context capacity")
        generate(args)
