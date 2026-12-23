r"""Two-rank real-import MoE dispatch test and timing; requires two Ascend NPUs.

  source /path/to/activate.sh
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_VERSION=0.34.0 VLLM_PLUGINS='' \
    PYTHONPATH=/path/to/edited-vllm-ascend:/path/to/vllm \
    python benchmarks/benchmark_ep2_dispatch.py --original ../base/vllm_ascend/ops/fused_moe/token_dispatcher.py

Both ranks initialize HCCL and perform one all-reduce handshake. The vLLM EP
accessor is replaced only by rank/world metadata because no vLLM engine is
initialized. The original dispatcher is imported as a separate module against
the edited checkout's dependencies; the builder is the edited checkout's real
builder. Default policy uses the PR's original 98304 routed-ID cutoff. Timings
include real dispatch/routing, not model layers or a service workload.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

KEYS = ("lookup", "default", "two", "single")


def worker(rank, original):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import (
        MoERangeMaskThresholds,
        get_hardware_profile,
    )
    from vllm_ascend.ops.fused_moe import token_dispatcher as edited
    from vllm_ascend.ops.fused_moe.dataclass.fused_experts import (
        build_fused_experts_input,
    )
    from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
        build_token_dispatch_input,
    )
    from vllm_ascend.quantization.quant_type import QuantType

    if (
        hashlib.sha256(original.read_bytes()).hexdigest()
        != "2ada7f9823667c68633cc291e7308286343b941ed801da2e999438a42717ebfe"
    ):
        raise ValueError("Expected the unmodified token_dispatcher.py from 322575ec")
    spec = importlib.util.spec_from_file_location("original_dispatcher", original)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=2, init_method="env://")
    handshake = torch.tensor([rank + 1], dtype=torch.int32, device=f"npu:{rank}")
    dist.all_reduce(handshake)
    assert handshake.item() == 3
    old.get_ep_group = edited.get_ep_group = lambda: NS(rank_in_group=rank, world_size=2)
    device = torch.device("npu", rank)
    stream = torch.npu.Stream()
    torch.manual_seed(123 + rank)
    default_policy = MoERangeMaskThresholds(quantized=49152, unquantized=98304)
    force_policy = MoERangeMaskThresholds(quantized=0, unquantized=0)
    edited_policy = get_hardware_profile(AscendDeviceType.A2).moe_range_mask_thresholds
    layer = NS(
        expert_placement_strategy="linear",
        moe_range_mask_thresholds=edited_policy,
        moe_config=NS(ep_size=2, moe_parallel_config=NS(enable_eplb=False)),
        expert_map_manager=NS(num_fused_shared_experts=0),
    )
    results = []
    try:
        with torch.npu.stream(stream):
            shapes = [(n, 256, 8, False) for n in (5, 40, 80, 128, 4096)] + [
                (80, 384, 6, False),
                (5, 256, 1, True),
            ]
            for n, experts, k, on_input in shapes:
                local = experts // 2
                mapping = torch.full((experts,), -1, dtype=torch.int32, device=device)
                mapping[rank * local : (rank + 1) * local] = torch.arange(local, dtype=torch.int32, device=device)
                ids = torch.randint(0, experts, (n, k), dtype=torch.int32, device=device)
                ids[0, 0] = local - 1
                if k > 1:
                    ids[0, 1] = local
                weights = torch.randn((n, k), dtype=torch.float32, device=device)
                weights[0, 0] = -0.0
                hidden = torch.randn((n, 2048), dtype=torch.bfloat16, device=device)
                inputs, dispatchers = {}, {}
                for key in KEYS:
                    layer.expert_placement_strategy = "round_robin" if key == "lookup" else "linear"
                    layer.moe_range_mask_thresholds = (
                        None
                        if key == "lookup"
                        else force_policy
                        if key == "two"
                        else edited_policy
                        if key == "single"
                        else default_policy
                    )
                    fused = build_fused_experts_input(
                        hidden_states=hidden,
                        topk_ids=ids,
                        topk_weights=weights,
                        layer=layer,
                        expert_map=mapping,
                        quant_type=QuantType.NONE,
                        apply_router_weight_on_input=on_input,
                    )
                    inputs[key] = build_token_dispatch_input(fused_experts_input=fused)
                    impl = edited if key == "single" else old
                    dispatchers[key] = impl.TokenDispatcherWithAllGather(top_k=k, num_local_experts=local)
                flags = {key: inputs[key].routing.use_expert_range_mask for key in KEYS}
                assert flags["lookup"] is False and flags["two"] is True
                assert flags["default"] == (ids.numel() >= 98304)
                # The top-1 input-weight path deliberately disables the small policy.
                assert flags["single"] == (not on_input and 0 < ids.numel() <= 32768 or ids.numel() >= 98304)
                # Recheck a changed placement on the same layer after eligible linear input.
                layer.expert_placement_strategy = "round_robin"
                layer.moe_range_mask_thresholds = edited_policy
                interleaved = torch.full_like(mapping, -1)
                interleaved[rank::2] = torch.arange(local, dtype=torch.int32, device=device)
                remapped_fused = build_fused_experts_input(
                    hidden_states=hidden,
                    topk_ids=ids,
                    topk_weights=weights,
                    layer=layer,
                    expert_map=interleaved,
                    quant_type=QuantType.NONE,
                    apply_router_weight_on_input=on_input,
                )
                remapped_input = build_token_dispatch_input(fused_experts_input=remapped_fused)
                assert remapped_input.routing.use_expert_range_mask is False
                remapped_output = dispatchers["single"].token_dispatch(remapped_input)
                expected_remapped = weights * (interleaved[ids] != -1)
                assert torch.equal(
                    remapped_output.combine_metadata.topk_weights.view(torch.int32),
                    expected_remapped.view(torch.int32),
                )

                def dispatch(key, dispatchers=dispatchers, inputs=inputs):
                    return dispatchers[key].token_dispatch(inputs[key])

                def equal(a, b):
                    if not torch.equal(a.group_list, b.group_list):
                        return False
                    live = int(a.group_list.sum().item())
                    return (
                        torch.equal(
                            a.combine_metadata.topk_weights.view(torch.int32),
                            b.combine_metadata.topk_weights.view(torch.int32),
                        )
                        and torch.equal(
                            a.combine_metadata.topk_weights.to(torch.bfloat16).view(torch.int16),
                            b.combine_metadata.topk_weights.to(torch.bfloat16).view(torch.int16),
                        )
                        and torch.equal(
                            a.combine_metadata.expanded_row_idx,
                            b.combine_metadata.expanded_row_idx,
                        )
                        and torch.equal(
                            a.hidden_states[:live].view(torch.int16),
                            b.hidden_states[:live].view(torch.int16),
                        )
                    )

                def verify_weights(out, mapping=mapping, ids=ids, weights=weights):
                    mask = mapping[ids] != -1
                    expected = weights * mask
                    return torch.equal(
                        out.combine_metadata.topk_weights.view(torch.int32),
                        expected.view(torch.int32),
                    )

                eager = {key: dispatch(key) for key in KEYS}
                stream.synchronize()
                eager_ok = {key: equal(eager[key], eager["lookup"]) and verify_weights(eager[key]) for key in KEYS}
                assert all(eager_ok.values()), f"eager mismatch: {eager_ok}"
                graphs, outputs = {}, {}
                for key in KEYS:
                    for _ in range(4):
                        dispatch(key)
                    stream.synchronize()
                    graphs[key] = torch.npu.NPUGraph()
                    with torch.npu.graph(graphs[key], stream=stream):
                        outputs[key] = dispatch(key)
                    for _ in range(8):
                        graphs[key].replay()
                stream.synchronize()
                graph_ok = {key: equal(outputs[key], eager["lookup"]) and verify_weights(outputs[key]) for key in KEYS}
                assert all(graph_ok.values()), f"graph mismatch: {graph_ok}"
                ids.copy_((ids + local) % experts)
                weights.mul_(-0.75)
                hidden.mul_(0.5)
                for graph in graphs.values():
                    graph.replay()
                reference = dispatch("lookup")
                stream.synchronize()
                changed_ok = {key: equal(outputs[key], reference) and verify_weights(outputs[key]) for key in KEYS}
                assert all(changed_ok.values()), f"changed replay mismatch: {changed_ok}"
                samples = {"eager": [], "graph": []}
                repeats = 30 if n < 4096 else 8
                for mode, mode_samples in samples.items():
                    for i in range(4):
                        row = {}
                        for key in KEYS if i % 2 == 0 else KEYS[::-1]:
                            a, b = (
                                torch.npu.Event(enable_timing=True),
                                torch.npu.Event(enable_timing=True),
                            )
                            a.record(stream)
                            for _ in range(repeats):
                                if mode == "graph":
                                    graphs[key].replay()
                                else:
                                    dispatch(key)
                            b.record(stream)
                            b.synchronize()
                            row[key] = a.elapsed_time(b) * 1000 / repeats
                        mode_samples.append(row)
                results.append(
                    {
                        "rows": n,
                        "experts": experts,
                        "topk": k,
                        "apply_weight_on_input": on_input,
                        "flags": flags,
                        "layout_fallback_equal": True,
                        "eager_equal": eager_ok,
                        "graph_equal": graph_ok,
                        "changed_equal": changed_ok,
                        "samples_us": samples,
                        "median_us": {
                            mode: {key: statistics.median(row[key] for row in rows) for key in KEYS}
                            for mode, rows in samples.items()
                        },
                    }
                )
                print(json.dumps({"rank": rank, "result": results[-1]}), flush=True)
                del eager, graphs, outputs
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--rank", type=int, choices=(0, 1))
    a = p.parse_args()
    if a.rank is not None:
        worker(a.rank, a.original.resolve())
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29587")
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                __file__,
                "--original",
                str(a.original.resolve()),
                "--rank",
                str(r),
            ]
        )
        for r in (0, 1)
    ]
    try:
        deadline = time.monotonic() + 600
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                raise RuntimeError("worker failed; terminating peer")
            if time.monotonic() > deadline:
                raise TimeoutError("worker timeout; terminating peers")
            time.sleep(0.2)
        codes = [p.returncode for p in procs]
        if any(codes):
            raise RuntimeError(f"worker exits: {codes}")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            p.wait()


if __name__ == "__main__":
    main()
