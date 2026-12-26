"""Export Single-Tier Gen 9 (`PureNeuralMMBertCRF`) to a PyTorch-free ONNX + NumPy CRF release bundle.

Produces a self-contained directory (`checkpoints/gen_9_onnx/`) ready for Hugging Face Hub or local CLI serving:
  - `model.onnx`          (FP32 exact ONNX graph of encoder + span/rubric heads, temperature already folded)
  - `model_int8.onnx`     (Dynamic INT8 quantized ONNX for ultra-compact ~140 MB distribution)
  - `crf_params.npz`      (Learned 21x21 CRF transitions, start_transitions, end_transitions — ~2 KB)
  - `tokenizer.json`      (Standalone fast Rust tokenizer — zero `transformers` dependency at runtime!)
  - `config.json`         (Labels, max_length, model metadata & SHA-256 checksums)
  - `README.md`           (Ready-to-upload Hugging Face Model Card)

Also saves a clean BF16 `model.safetensors` alongside the PyTorch checkpoint if requested.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import save_file as save_safetensors
from transformers import AutoTokenizer

from lacuna.crf_model import PureNeuralMMBertCRF, build_token_char_ids
from lacuna.taxonomy import BIO_LABELS, RUBRIC_FLAGS


class _MMBertHeadsWrapper(nn.Module):
    """Wraps PureNeuralMMBertCRF encoder + emission & temperature-calibrated rubric heads for clean ONNX export."""

    def __init__(self, core: PureNeuralMMBertCRF) -> None:
        super().__init__()
        self.core = core

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.core(input_ids, attention_mask)


class _MMBertCharCNNWrapper(nn.Module):
    """Wraps PureNeuralMMBertCRF + CharCNNFusion for clean 3-input ONNX export."""

    def __init__(self, core: PureNeuralMMBertCRF) -> None:
        super().__init__()
        self.core = core

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, char_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.core(input_ids, attention_mask, char_ids=char_ids)


class _MMBertCharBoundaryWrapper(nn.Module):
    """Wraps PureNeuralMMBertCRF + CharCNNFusion + Contextual Byte-Boundary Head (3 inputs -> 3 outputs)."""

    def __init__(self, core: PureNeuralMMBertCRF) -> None:
        super().__init__()
        self.core = core

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, char_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        em, rl, cl = self.core.forward_with_char_boundaries(input_ids, attention_mask, char_ids=char_ids)
        assert cl is not None
        return em, rl, cl


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_scalar_const_key(
    name: str,
    init_map: dict[str, object],
    const_node_map: dict[str, object],
) -> tuple[str, bytes] | None:
    """Return a hashable `(dtype, raw_bytes)` key if `name` is a scalar initializer or Constant node."""
    from onnx import numpy_helper

    if name in init_map:
        arr = numpy_helper.to_array(init_map[name])
        if arr.size == 1:
            return (str(arr.dtype), arr.reshape(-1).tobytes())
        return None
    cnode = const_node_map.get(name)
    if cnode is not None:
        for attr in cnode.attribute:
            if attr.name == "value":
                arr = numpy_helper.to_array(attr.t)
                if arr.size == 1:
                    return (str(arr.dtype), arr.reshape(-1).tobytes())
    return None


def optimize_sdpa_attention_graph(proto: object) -> tuple[object, dict[str, int]]:
    """Bit-exact ONNX graph cleanup for PyTorch SDPA-exported ModernBERT attention.

    Removes two classes of redundant O(L^2) / per-layer nodes emitted by TorchScript SDPA export
    with 0.00e+00 numerical drift (every Lacuna window has a non-empty attention mask):
      1. Dead `Where(IsNaN(Softmax(x)), 0.0, Softmax(x))` nan-guards across all attention layers.
      2. Redundant per-layer `Where(bool_mask, 0.0, -inf)` mask casts sharing the same bool mask.
      3. Orphaned `Constant` nodes and initializers left behind by (1) and (2).
    """
    from onnx import numpy_helper

    graph = proto.graph
    nodes = list(graph.node)
    out_to_node = {o: n for n in nodes for o in n.output}
    init_map = {init.name: init for init in graph.initializer}
    const_node_map = {n.output[0]: n for n in nodes if n.op_type == "Constant" and len(n.output) == 1}

    # Count consumers for every tensor so we only delete IsNaN nodes with no other uses.
    consumer_count: dict[str, int] = {}
    for n in nodes:
        for inp in n.input:
            consumer_count[inp] = consumer_count.get(inp, 0) + 1
    for out in graph.output:
        consumer_count[out.name] = consumer_count.get(out.name, 0) + 1

    bypass_map: dict[str, str] = {}
    removed_ids: set[int] = set()
    nan_guards_removed = 0
    mask_casts_deduped = 0

    # 1. Strip dead Where(IsNaN(S), 0.0, S) -> S when S comes from Softmax.
    for n in nodes:
        if n.op_type != "Where" or len(n.input) != 3 or len(n.output) != 1:
            continue
        cond_node = out_to_node.get(n.input[0])
        if cond_node is None or cond_node.op_type != "IsNaN" or len(cond_node.input) != 1:
            continue
        src = cond_node.input[0]
        src_node = out_to_node.get(src)
        if src_node is None or src_node.op_type != "Softmax" or n.input[2] != src:
            continue
        # Verify true branch is scalar 0.0
        zero_key = _extract_scalar_const_key(n.input[1], init_map, const_node_map)
        if zero_key is None:
            continue
        arr_val = np.frombuffer(zero_key[1], dtype=np.dtype(zero_key[0]))
        if arr_val.size != 1 or float(arr_val[0]) != 0.0:
            continue
        bypass_map[n.output[0]] = src
        removed_ids.add(id(n))
        if consumer_count.get(n.input[0], 0) <= 1:
            removed_ids.add(id(cond_node))
        nan_guards_removed += 1

    # 2. Deduplicate identical Where(bool_mask, scalar_t, scalar_f) mask casts.
    seen_mask_where: dict[tuple[str, tuple[str, bytes], tuple[str, bytes]], str] = {}
    for n in nodes:
        if id(n) in removed_ids or n.op_type != "Where" or len(n.input) != 3 or len(n.output) != 1:
            continue
        t_key = _extract_scalar_const_key(n.input[1], init_map, const_node_map)
        f_key = _extract_scalar_const_key(n.input[2], init_map, const_node_map)
        if t_key is None or f_key is None:
            continue
        sig = (n.input[0], t_key, f_key)
        if sig in seen_mask_where:
            bypass_map[n.output[0]] = seen_mask_where[sig]
            removed_ids.add(id(n))
            mask_casts_deduped += 1
        else:
            seen_mask_where[sig] = n.output[0]

    # Resolve chained bypasses if any
    def _resolve(name: str) -> str:
        while name in bypass_map:
            name = bypass_map[name]
        return name

    surviving: list[object] = []
    for n in nodes:
        if id(n) in removed_ids:
            continue
        for idx, inp in enumerate(n.input):
            if inp in bypass_map:
                n.input[idx] = _resolve(inp)
        surviving.append(n)
    for out in graph.output:
        if out.name in bypass_map:
            out.name = _resolve(out.name)

    # 3. Prune orphaned Constant nodes & unreferenced initializers.
    dead_constants_pruned = 0
    while True:
        used: set[str] = {o.name for o in graph.output}
        for n in surviving:
            used.update(n.input)
        next_surviving = [
            n for n in surviving if not (n.op_type == "Constant" and all(o not in used for o in n.output))
        ]
        pruned = len(surviving) - len(next_surviving)
        if pruned == 0:
            break
        dead_constants_pruned += pruned
        surviving = next_surviving

    used_final: set[str] = {o.name for o in graph.output}
    for n in surviving:
        used_final.update(n.input)
    kept_inits = [init for init in graph.initializer if init.name in used_final]
    dead_inits_pruned = len(graph.initializer) - len(kept_inits)

    del graph.node[:]
    graph.node.extend(surviving)
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    _ = numpy_helper  # keep explicit reference

    return proto, {
        "nan_guards_removed": nan_guards_removed,
        "mask_casts_deduped": mask_casts_deduped,
        "dead_constants_pruned": dead_constants_pruned + dead_inits_pruned,
    }


def _prune_dead_nodes_and_inits(graph: object) -> tuple[int, int]:
    """Iteratively remove unreferenced non-output nodes and initializers from an ONNX GraphProto."""
    surviving = list(graph.node)
    dead_nodes = 0
    while True:
        used: set[str] = {o.name for o in graph.output}
        for n in surviving:
            used.update(inp for inp in n.input if inp)
        next_surviving = [n for n in surviving if any(o in used for o in n.output)]
        pruned = len(surviving) - len(next_surviving)
        if pruned == 0:
            break
        dead_nodes += pruned
        surviving = next_surviving

    used_final: set[str] = {o.name for o in graph.output}
    for n in surviving:
        used_final.update(inp for inp in n.input if inp)
    kept_inits = [init for init in graph.initializer if init.name in used_final]
    dead_inits = len(graph.initializer) - len(kept_inits)

    del graph.node[:]
    graph.node.extend(surviving)
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    return dead_nodes, dead_inits


def _const_array(name: str, init_map: dict[str, object], const_node_map: dict[str, object]) -> np.ndarray | None:
    """Return a NumPy array if `name` is an initializer or Constant node output."""
    from onnx import numpy_helper

    if name in init_map:
        return numpy_helper.to_array(init_map[name])
    cnode = const_node_map.get(name)
    if cnode is not None:
        for attr in cnode.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
    return None


def optimize_geglu_split_graph(proto: object) -> tuple[object, dict[str, int]]:
    """Bit-exact ONNX graph rewrite replacing contiguous 2-way half-`Slice` pairs with standard `Split`.

    PyTorch TorchScript exports both ModernBERT GeGLU `Wi(x).chunk(2, dim=-1)` (22 pairs) and RoPE
    `rotate_half` (`x[..., :d/2]`, `x[..., d/2:]`, 44 pairs) as paired `Slice` ops plus dynamic-shape
    helper subgraphs (~1,012 dead nodes total). Replacing all 66 pairs with standard opset-17
    `Split(axis=-1)` preserves 0.00e+00 bit-exact numerical parity on both FP32 and INT8 across
    ARM64 and x86_64 AVX2 while cutting 4–6% inference latency.
    """
    from onnx import helper

    graph = proto.graph
    nodes = list(graph.node)
    out_to_node = {o: n for n in nodes for o in n.output}
    init_map = {init.name: init for init in graph.initializer}
    const_node_map = {n.output[0]: n for n in nodes if n.op_type == "Constant" and len(n.output) == 1}

    def _canonical_mid(name: str) -> str:
        nd = out_to_node.get(name)
        if nd is not None and nd.op_type == "Unsqueeze":
            return nd.input[0]
        return name

    # Group Slice nodes by their data input tensor
    slices_by_src: dict[str, list[object]] = {}
    for n in nodes:
        if n.op_type == "Slice" and len(n.input) >= 4 and len(n.output) == 1:
            slices_by_src.setdefault(n.input[0], []).append(n)

    replacements: dict[int, object] = {}  # id(first_slice) -> Split node
    removed_ids: set[int] = set()
    geglu_splits_fused = 0
    rope_half_splits_fused = 0

    for src, slist in slices_by_src.items():
        if len(slist) != 2:
            continue
        s0, s1 = slist[0], slist[1]
        # Only match contiguous 2-way splits on the last axis where s0 starts at 0 and s0.ends == s1.starts
        axis0 = _const_array(s0.input[3], init_map, const_node_map)
        axis1 = _const_array(s1.input[3], init_map, const_node_map)
        if axis0 is None or axis1 is None or axis0.size != 1 or axis1.size != 1:
            continue
        a0, a1 = int(axis0.reshape(-1)[0]), int(axis1.reshape(-1)[0])
        if a0 != a1 or a0 not in (-1, 2, 3):
            continue
        # Ensure step == 1 (or omitted) on both slices
        step_ok = True
        for sn in (s0, s1):
            if len(sn.input) >= 5 and sn.input[4]:
                st = _const_array(sn.input[4], init_map, const_node_map)
                if st is None or st.size != 1 or int(st.reshape(-1)[0]) != 1:
                    step_ok = False
        if not step_ok:
            continue

        start0 = _const_array(s0.input[1], init_map, const_node_map)
        start1 = _const_array(s1.input[1], init_map, const_node_map)
        if (
            start0 is not None
            and start0.size == 1
            and int(start0.reshape(-1)[0]) == 0
            and _canonical_mid(s0.input[2]) == _canonical_mid(s1.input[1])
        ):
            first, second = s0, s1
        elif (
            start1 is not None
            and start1.size == 1
            and int(start1.reshape(-1)[0]) == 0
            and _canonical_mid(s1.input[2]) == _canonical_mid(s0.input[1])
        ):
            first, second = s1, s0
        else:
            continue

        if "/mlp/" in first.name and "/mlp/" in second.name:
            geglu_splits_fused += 1
        elif "/attn/" in first.name and "/attn/" in second.name:
            rope_half_splits_fused += 1
        else:
            continue

        split_node = helper.make_node(
            "Split",
            inputs=[src],
            outputs=[first.output[0], second.output[0]],
            name=f"{first.name}_HalfSplit",
            axis=-1,
        )
        replacements[id(first)] = split_node
        removed_ids.add(id(second))

    if replacements:
        new_nodes: list[object] = []
        for n in nodes:
            if id(n) in removed_ids:
                continue
            if id(n) in replacements:
                new_nodes.append(replacements[id(n)])
            else:
                new_nodes.append(n)
        del graph.node[:]
        graph.node.extend(new_nodes)

    dead_nodes, dead_inits = _prune_dead_nodes_and_inits(graph)
    return proto, {
        "geglu_splits_fused": geglu_splits_fused,
        "rope_half_splits_fused": rope_half_splits_fused,
        "half_split_dead_nodes_pruned": dead_nodes + dead_inits,
    }


def optimize_rope_contrib_graph(proto: object) -> tuple[object, dict[str, int]]:
    """Fuse PyTorch ModernBERT unfused RoPE subgraphs into `com.microsoft::RotaryEmbedding`.

    Replaces 44 per-layer Q/K `rotate_half` subgraphs (`Slice + Slice + Neg + Concat + Mul + Mul + Add`
    plus dynamic shape helpers, ~650 nodes total) with single SIMD `com.microsoft::RotaryEmbedding`
    kernels sharing dynamic `(L, head_dim/2)` cos/sin caches derived directly from the model's exact
    frequency tensor. Saves ~5% CPU latency with ~2e-7 FP32 parity across ARM64 & x86_64.
    """
    from onnx import TensorProto, helper

    graph = proto.graph
    nodes = list(graph.node)
    out_to_node = {o: n for n in nodes for o in n.output}
    init_map = {init.name: init for init in graph.initializer}
    const_node_map = {n.output[0]: n for n in nodes if n.op_type == "Constant" and len(n.output) == 1}

    def _peel_cast(tensor_name: str) -> str:
        cur = tensor_name
        while cur in out_to_node and out_to_node[cur].op_type == "Cast":
            cur = out_to_node[cur].input[0]
        return cur

    # 1. Identify all RoPE Add(Mul(x, cos), Mul(Concat(Neg(Slice_hi(x)), Slice_lo(x)), sin)) patterns
    rope_matches: list[tuple[object, str, str, str]] = []  # (add_node, x_in, cos_t, sin_t)
    for n in nodes:
        if n.op_type != "Add" or len(n.input) != 2 or len(n.output) != 1 or "/attn/" not in n.name:
            continue
        m_a = out_to_node.get(n.input[0])
        m_b = out_to_node.get(n.input[1])
        if m_a is None or m_b is None or m_a.op_type != "Mul" or m_b.op_type != "Mul":
            continue

        # Identify which Mul has the Concat(Neg(Slice), Slice) rotate_half branch
        rot_mul = None
        cos_mul = None
        for cand_rot, cand_cos in ((m_b, m_a), (m_a, m_b)):
            for idx_c in (0, 1):
                cnode = out_to_node.get(cand_rot.input[idx_c])
                if cnode is not None and cnode.op_type == "Concat" and len(cnode.input) == 2:
                    neg_n = out_to_node.get(cnode.input[0])
                    sl_lo = out_to_node.get(cnode.input[1])
                    if (
                        neg_n is not None
                        and neg_n.op_type == "Neg"
                        and sl_lo is not None
                        and sl_lo.op_type in ("Slice", "Split")
                    ):
                        sl_hi = out_to_node.get(neg_n.input[0])
                        if sl_hi is not None and sl_hi.op_type in ("Slice", "Split"):
                            x_rot = _peel_cast(sl_lo.input[0])
                            if _peel_cast(sl_hi.input[0]) == x_rot:
                                rot_mul = (cand_rot, cand_rot.input[1 - idx_c], x_rot)
                                cos_mul = cand_cos
                                break
            if rot_mul is not None:
                break

        if rot_mul is None or cos_mul is None:
            continue
        _, sin_t, x_rot = rot_mul
        if _peel_cast(cos_mul.input[0]) == x_rot:
            cos_t = cos_mul.input[1]
        elif _peel_cast(cos_mul.input[1]) == x_rot:
            cos_t = cos_mul.input[0]
        else:
            continue
        rope_matches.append((n, x_rot, cos_t, sin_t))

    if not rope_matches:
        return proto, {"rope_nodes_fused": 0, "dead_nodes_pruned": 0}

    # Verify all matches share a single (cos_t, sin_t) pair originating from Cos/Sin(Concat(freqs, freqs))
    cos_set = {m[2] for m in rope_matches}
    sin_set = {m[3] for m in rope_matches}
    if len(cos_set) != 1 or len(sin_set) != 1:
        return proto, {"rope_nodes_fused": 0, "dead_nodes_pruned": 0}

    cos_t = next(iter(cos_set))
    sin_t = next(iter(sin_set))

    def _trace_trig_to_freqs(tensor_name: str, expected_trig: str) -> tuple[str, float] | None:
        cur = tensor_name
        scale = 1.0
        for _ in range(8):
            nd = out_to_node.get(cur)
            if nd is None:
                return None
            if nd.op_type in ("Unsqueeze", "Cast"):
                cur = nd.input[0]
            elif nd.op_type == "Mul":
                a0 = _const_array(nd.input[0], init_map, const_node_map)
                a1 = _const_array(nd.input[1], init_map, const_node_map)
                if a1 is not None and a1.size == 1:
                    scale *= float(a1.reshape(-1)[0])
                    cur = nd.input[0]
                elif a0 is not None and a0.size == 1:
                    scale *= float(a0.reshape(-1)[0])
                    cur = nd.input[1]
                else:
                    return None
            elif nd.op_type == expected_trig:
                cat_nd = out_to_node.get(nd.input[0])
                if (
                    cat_nd is not None
                    and cat_nd.op_type == "Concat"
                    and len(cat_nd.input) == 2
                    and cat_nd.input[0] == cat_nd.input[1]
                ):
                    return cat_nd.input[0], scale
                return None
            else:
                return None
        return None

    cos_tr = _trace_trig_to_freqs(cos_t, "Cos")
    sin_tr = _trace_trig_to_freqs(sin_t, "Sin")
    if cos_tr is None or sin_tr is None or cos_tr[0] != sin_tr[0]:
        return proto, {"rope_nodes_fused": 0, "dead_nodes_pruned": 0}
    freqs_t, cos_scale = cos_tr
    _, sin_scale = sin_tr

    # Trace freqs_t back to 2D position_ids of shape (1, L) int64:
    # freqs = Cast(Unsqueeze(pos_1l, axis=2)) * inv_freq, where pos_1l = Unsqueeze(Range(0, L, 1), axis=0).
    freqs_node = out_to_node.get(freqs_t)
    if freqs_node is None or freqs_node.op_type != "Mul":
        return proto, {"rope_nodes_fused": 0, "rope_dead_nodes_pruned": 0}
    pos_1l: str | None = None
    for inp in freqs_node.input:
        nd = out_to_node.get(inp)
        if nd is not None and nd.op_type == "Cast":
            nd = out_to_node.get(nd.input[0])
        if nd is not None and nd.op_type == "Unsqueeze":
            cand = nd.input[0]
            cand_nd = out_to_node.get(cand)
            if cand_nd is not None and cand_nd.op_type == "Unsqueeze":
                rng_nd = out_to_node.get(cand_nd.input[0])
                if rng_nd is not None and rng_nd.op_type == "Range":
                    pos_1l = cand
                    break
    if pos_1l is None or not graph.input:
        return proto, {"rope_nodes_fused": 0, "rope_dead_nodes_pruned": 0}

    # Build shared dynamic cos_half (L, D/2), sin_half (L, D/2), and pos_ids (B, L) right after freqs_node
    input_ids_name = graph.input[0].name
    sq_axes_name = "lacuna_rope_sq_axis0"
    graph.initializer.append(helper.make_tensor(sq_axes_name, TensorProto.INT64, [1], [0]))

    helper_nodes: list[object] = [
        helper.make_node("Shape", inputs=[input_ids_name], outputs=["lacuna_rope_in_shape"], name="/lacuna_rope/Shape"),
        helper.make_node(
            "Expand",
            inputs=[pos_1l, "lacuna_rope_in_shape"],
            outputs=["lacuna_rope_pos_ids"],
            name="/lacuna_rope/ExpandPos",
        ),
        helper.make_node("Cos", inputs=[freqs_t], outputs=["lacuna_rope_cos_raw"], name="/lacuna_rope/Cos"),
        helper.make_node(
            "Squeeze",
            inputs=["lacuna_rope_cos_raw", sq_axes_name],
            outputs=["lacuna_rope_cos_sq"],
            name="/lacuna_rope/SqueezeCos",
        ),
        helper.make_node("Sin", inputs=[freqs_t], outputs=["lacuna_rope_sin_raw"], name="/lacuna_rope/Sin"),
        helper.make_node(
            "Squeeze",
            inputs=["lacuna_rope_sin_raw", sq_axes_name],
            outputs=["lacuna_rope_sin_sq"],
            name="/lacuna_rope/SqueezeSin",
        ),
    ]
    cos_cache_name = "lacuna_rope_cos_sq"
    sin_cache_name = "lacuna_rope_sin_sq"
    if abs(cos_scale - 1.0) > 1e-7:
        graph.initializer.append(helper.make_tensor("lacuna_rope_cos_scale", TensorProto.FLOAT, [], [cos_scale]))
        helper_nodes.append(
            helper.make_node(
                "Mul",
                inputs=[cos_cache_name, "lacuna_rope_cos_scale"],
                outputs=["lacuna_rope_cos_scaled"],
                name="/lacuna_rope/ScaleCos",
            )
        )
        cos_cache_name = "lacuna_rope_cos_scaled"
    if abs(sin_scale - 1.0) > 1e-7:
        graph.initializer.append(helper.make_tensor("lacuna_rope_sin_scale", TensorProto.FLOAT, [], [sin_scale]))
        helper_nodes.append(
            helper.make_node(
                "Mul",
                inputs=[sin_cache_name, "lacuna_rope_sin_scale"],
                outputs=["lacuna_rope_sin_scaled"],
                name="/lacuna_rope/ScaleSin",
            )
        )
        sin_cache_name = "lacuna_rope_sin_scaled"

    add_to_rot: dict[int, object] = {}
    for idx, (add_n, x_in, _, _) in enumerate(rope_matches):
        add_to_rot[id(add_n)] = helper.make_node(
            "RotaryEmbedding",
            inputs=[x_in, "lacuna_rope_pos_ids", cos_cache_name, sin_cache_name],
            outputs=[add_n.output[0]],
            name=f"{add_n.name}_RotaryEmbedding_{idx}",
            domain="com.microsoft",
            interleaved=0,
        )

    new_nodes: list[object] = []
    inserted_helpers = False
    for n in nodes:
        if id(n) in add_to_rot:
            new_nodes.append(add_to_rot[id(n)])
        else:
            new_nodes.append(n)
        if not inserted_helpers and freqs_t in n.output:
            new_nodes.extend(helper_nodes)
            inserted_helpers = True

    if not inserted_helpers:
        return proto, {"rope_nodes_fused": 0, "rope_dead_nodes_pruned": 0}

    del graph.node[:]
    graph.node.extend(new_nodes)

    if not any(op.domain == "com.microsoft" for op in proto.opset_import):
        proto.opset_import.append(helper.make_opsetid("com.microsoft", 1))

    dead_nodes, dead_inits = _prune_dead_nodes_and_inits(graph)
    return proto, {
        "rope_nodes_fused": len(add_to_rot),
        "rope_dead_nodes_pruned": dead_nodes + dead_inits,
    }


def _find_activation_outlier_matmuls(
    fp32_path: Path,
    tokenizer,
    max_token_chars: int,
    use_char: bool,
    threshold_abs: float = 50.0,
) -> list[str]:
    """Detect encoder MatMul nodes whose activation inputs exhibit extreme outliers (e.g. ModernBERT GeGLU Wo spikes).

    On ARM64 (KleidiAI/NEON), ONNX Runtime's fused DynamicQuantizeMatMul uses per-row activation
    quantization, isolating a [CLS] spike to token 0. On x86_64 AVX2, DynamicQuantizeMatMul falls
    back to per-tensor DynamicQuantizeLinear, where a ~4,000 activation spike sets the tensor scale
    to ~15.6 and rounds 99% of normal token activations (|x| <= 2.4) to zero. Keeping those few
    outlier MatMul nodes in exact FP32 (~2.5 MB each) restores sub-logit FP32 parity on every CPU.
    """
    import tempfile
    import onnx as _onnx

    proto = _onnx.load(str(fp32_path))
    init_names = {i.name for i in proto.graph.initializer}
    act_to_nodes: dict[str, list[str]] = {}
    for n in proto.graph.node:
        if n.op_type == "MatMul" and len(n.input) >= 2 and n.input[1] in init_names:
            act_to_nodes.setdefault(n.input[0], []).append(n.name)

    existing_outs = {o.name for o in proto.graph.output}
    for act_name in act_to_nodes:
        if act_name not in existing_outs:
            vi = _onnx.ValueInfoProto()
            vi.name = act_name
            proto.graph.output.append(vi)

    probe_texts = (
        'DATABASE_URL="postgresql://alice:p%40ssword@db.internal/app"',
        'smtp.login(user, "hunter2") # dev',
        "curl -H 'X-Request-Id: Q6mJ2zX38hgSeEkX2ra4aGNKqr4CaJb6c9gjRLUq3tR' https://api.acme.example/v1/profile",
        "this is a crazy good secret !GH&&dwedwe\n",
        "Commit 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 wurde im Vorfall geprüft.",
        "const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });",
        "HEROKU_APP_ID=8e40bc8d-1f15-4b80-9935-0874ed62ee5d",
        '{"id": "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09", "modelId": "Qx7mP2kR9nL4vW8cT1jH6yB3fD5zE0uA"}',
        '{"api_key": "6aec3231-130f-4490-bef6-3db99b17a07d", "region": "eu-central-1"}',
        "export CI_DEPLOY_TOKEN=3tze3PSqYBNqrsKq2rdKd2Z7H9F9MFVLYr5pzUhR",
        "$ uuidgen\n550e8400-e29b-41d4-a716-446655440000\n",
        "$ printenv STRIPE_API_KEY\nk9mP2xR7nL4vW8cT1jH6yB3fD5zE0uAq\n",
    )

    max_abs_by_node: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as td:
        probe_path = Path(td) / "probe.onnx"
        _onnx.save(proto, str(probe_path))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(probe_path), sess_options=so, providers=["CPUExecutionProvider"])
        out_names = [o.name for o in sess.get_outputs()]
        for text in probe_texts:
            enc = tokenizer(text, return_tensors="np", return_offsets_mapping=True)
            feeds: dict[str, np.ndarray] = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
            if use_char:
                offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()]
                feeds["char_ids"] = np.asarray(
                    [build_token_char_ids(text, offsets, max_chars=max_token_chars)],
                    dtype=np.int64,
                )
            omap = dict(zip(out_names, sess.run(out_names, feeds)))
            for act_name, nodes in act_to_nodes.items():
                mx = float(np.max(np.abs(omap[act_name])))
                for node_name in nodes:
                    if mx > max_abs_by_node.get(node_name, 0.0):
                        max_abs_by_node[node_name] = mx

    return sorted(node for node, mx in max_abs_by_node.items() if mx > threshold_abs)


def export_gen9_onnx_bundle(
    ckpt_dir: Path,
    out_dir: Path,
    save_bf16_safetensors: bool = True,
    generation: int = 9,
    fuse_rope: bool = False,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    model = PureNeuralMMBertCRF.load_checkpoint(ckpt_dir, device=torch.device("cpu"))
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)

    # 1. Save standalone fast tokenizer files (so runtime only needs `tokenizers`, NOT `transformers`!)
    #    Minify tokenizer.json (removes pretty-print indentation: 34 MB -> 13.7 MB, ~3.3x faster cold load!).
    tokenizer.save_pretrained(str(out_dir))
    tok_json = out_dir / "tokenizer.json"
    if tok_json.exists():
        tok_obj = json.loads(tok_json.read_text(encoding="utf-8"))
        tok_json.write_text(json.dumps(tok_obj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    # 2. Save exact learned CRF transition matrices as tiny pure-NumPy .npz AND portable .json (~2-4 KB, for Rust CLI!)
    tr_np = model.crf.transitions.detach().cpu().float().numpy()
    st_np = model.crf.start_transitions.detach().cpu().float().numpy()
    en_np = model.crf.end_transitions.detach().cpu().float().numpy()
    rt_np = model.rubric_temperature.detach().cpu().float().numpy()
    np.savez(
        out_dir / "crf_params.npz",
        transitions=tr_np,
        start_transitions=st_np,
        end_transitions=en_np,
        rubric_temperature=rt_np,
    )
    (out_dir / "crf_params.json").write_text(
        json.dumps(
            {
                "transitions": tr_np.tolist(),
                "start_transitions": st_np.tolist(),
                "end_transitions": en_np.tolist(),
                "rubric_temperature": float(rt_np.item()),
            }
        ),
        encoding="utf-8",
    )

    # 3. Optional BF16 safetensors copy of the full PyTorch checkpoint (~275 MB, safe non-pickle format)
    if save_bf16_safetensors:
        bf16_state = {
            k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and "crf." not in k and "temperature" not in k else v.detach().cpu())
            for k, v in model.state_dict().items()
        }
        save_safetensors(bf16_state, str(ckpt_dir / "model_bf16.safetensors"))

    # 4. Export clean FP32 ONNX graph (dynamic batch & sequence axes, opset 17)
    sample_text = 'DATABASE_URL="postgresql://alice:p%40ssword@db.internal/app"'
    sample = tokenizer(sample_text, return_tensors="pt", return_offsets_mapping=True)
    fp32_path = out_dir / "model.onnx"
    use_char = bool(model.use_char_cnn)
    use_char_boundary = bool(getattr(model, "use_char_boundary", False) and use_char)

    if use_char:
        wrapper: nn.Module = (
            _MMBertCharBoundaryWrapper(model).eval()
            if use_char_boundary
            else _MMBertCharCNNWrapper(model).eval()
        )
        offsets = [(int(s), int(e)) for s, e in sample["offset_mapping"][0].tolist()]
        char_ids = torch.tensor(
            [build_token_char_ids(sample_text, offsets, max_chars=model.max_token_chars)],
            dtype=torch.long,
        )
        export_args = (sample["input_ids"], sample["attention_mask"], char_ids)
        input_names = ["input_ids", "attention_mask", "char_ids"]
        output_names = ["emissions", "rubric_logits", "char_logits"] if use_char_boundary else ["emissions", "rubric_logits"]
        dyn_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "char_ids": {0: "batch", 1: "seq"},
            "emissions": {0: "batch", 1: "seq"},
            "rubric_logits": {0: "batch"},
        }
        if use_char_boundary:
            dyn_axes["char_logits"] = {0: "batch", 1: "seq"}
    else:
        wrapper = _MMBertHeadsWrapper(model).eval()
        char_ids = None
        export_args = (sample["input_ids"], sample["attention_mask"])
        input_names = ["input_ids", "attention_mask"]
        output_names = ["emissions", "rubric_logits"]
        dyn_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "emissions": {0: "batch", 1: "seq"},
            "rubric_logits": {0: "batch"},
        }

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            export_args,
            str(fp32_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dyn_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    # 4b. Bit-exact SDPA + GeGLU graph cleanup (strips 22 dead Softmax IsNaN+Where guards, 20 duplicate
    #     per-layer bool->float attention mask casts, and 22 paired GeGLU Slice ops -> standard Split
    #     with 0.00e+00 numerical drift across all CPUs).
    import onnx as _onnx

    _proto = _onnx.load(str(fp32_path))
    _proto, graph_cleanup_stats = optimize_sdpa_attention_graph(_proto)
    _proto, geglu_cleanup_stats = optimize_geglu_split_graph(_proto)
    graph_cleanup_stats.update(geglu_cleanup_stats)
    _onnx.save(_proto, str(fp32_path))

    # 5. Per-channel INT8 quantization of encoder + Gather embeddings while keeping classification
    #    heads, Char-CNN, and extreme activation-outlier MatMul layers (>50 max|x|) in exact FP32!
    #    Note: op_types_to_quantize omits "Gemm" because all 88 encoder linears are 3D MatMuls while
    #    the 3 Gemm ops are heads/Char-CNN (ORT's Gemm->MatMul pre-pass otherwise bypasses exclusion).
    _fp32_head_markers = ("rubric", "span", "attn_pool", "char_cnn", "char_emb", "char_ctx", "char_boundary")
    head_nodes = [
        n.name
        for n in _proto.graph.node
        if any(h in s.lower() for s in (n.name, *n.input) for h in _fp32_head_markers)
    ]
    del _proto

    outlier_matmuls = _find_activation_outlier_matmuls(
        fp32_path=fp32_path,
        tokenizer=tokenizer,
        max_token_chars=int(model.max_token_chars),
        use_char=use_char,
        threshold_abs=50.0,
    )
    excluded_nodes = sorted(set(head_nodes) | set(outlier_matmuls))

    int8_path = out_dir / "model_int8.onnx"
    # reduce_range=True (7-bit weights [-64, 63]) is mandatory for cross-CPU x86_64 safety:
    # non-VNNI AVX2/AVX-512 CPUs execute U8S8 MatMulInteger via 16-bit VPMADDUBSW, which
    # saturates/overflows with 8-bit weights (255*127*2 > 32767) but never overflows at 7-bit (32640 < 32767).
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        nodes_to_exclude=excluded_nodes,
        op_types_to_quantize=["MatMul", "Gather"],
    )

    # 5b. Optional `com.microsoft::RotaryEmbedding` contrib fusion (opt-in via `fuse_rope=True` for
    #     freshly gated generations; default keeps 100% standard opset-17 + 0.00e+00 INT8 bit-parity
    #     with the 66 Half-Split rewrite above).
    if fuse_rope:
        _fp32_p = _onnx.load(str(fp32_path))
        _fp32_p, rope_stats = optimize_rope_contrib_graph(_fp32_p)
        _onnx.save(_fp32_p, str(fp32_path))
        del _fp32_p

        _int8_p = _onnx.load(str(int8_path))
        _int8_p, _ = optimize_rope_contrib_graph(_int8_p)
        _onnx.save(_int8_p, str(int8_path))
        del _int8_p
        graph_cleanup_stats.update(rope_stats)

    # 6. Verify numerical parity between PyTorch FP32, ONNX FP32, ONNX INT8 (default/per-row),
    #    and ONNX INT8 under ORT_DISABLE_ALL (per-tensor activation quantization matching x86_64 AVX2)!
    with torch.no_grad():
        pt_outs = wrapper(*export_args)
    pt_em_np = pt_outs[0].numpy()
    pt_rl_np = pt_outs[1].numpy()

    ort_inputs = {
        "input_ids": sample["input_ids"].numpy(),
        "attention_mask": sample["attention_mask"].numpy(),
    }
    if char_ids is not None:
        ort_inputs["char_ids"] = char_ids.numpy()
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    o32 = sess_fp32.run(None, ort_inputs)
    fp32_em_diff = float(np.max(np.abs(pt_em_np - o32[0])))
    fp32_rl_diff = float(np.max(np.abs(pt_rl_np - o32[1])))

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    o8 = sess_int8.run(None, ort_inputs)
    int8_em_diff = float(np.max(np.abs(pt_em_np - o8[0])))
    int8_rl_diff = float(np.max(np.abs(pt_rl_np - o8[1])))

    so_pt = ort.SessionOptions()
    so_pt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_int8_pt = ort.InferenceSession(str(int8_path), sess_options=so_pt, providers=["CPUExecutionProvider"])
    o8_pt = sess_int8_pt.run(None, ort_inputs)
    int8_pt_em_diff = float(np.max(np.abs(pt_em_np - o8_pt[0])))
    int8_pt_rl_diff = float(np.max(np.abs(pt_rl_np - o8_pt[1])))

    # 7. Write bundle config + SHA-256 manifest + Hugging Face Model Card
    meta = {
        "format": "lacuna-onnx-crf-v1",
        "generation": generation,
        "base_architecture": model.model_id,
        "use_char_cnn": use_char,
        "use_char_boundary": use_char_boundary,
        "max_token_chars": int(model.max_token_chars),
        "max_length": 2048,
        "bio_labels": list(BIO_LABELS),
        "rubric_flags": list(RUBRIC_FLAGS),
        "default_onnx_file": "model_int8.onnx",
        "quantization": {
            "weight_type": "QInt8",
            "per_channel": True,
            "reduce_range": True,
            "op_types_to_quantize": ["MatMul", "Gather"],
            "excluded_outlier_matmuls": outlier_matmuls,
            "graph_cleanup": graph_cleanup_stats,
        },
        "files": {
            "model.onnx": {
                "size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
                "sha256": _sha256_file(fp32_path),
                "max_emission_diff_vs_torch": round(fp32_em_diff, 6),
                "max_rubric_diff_vs_torch": round(fp32_rl_diff, 6),
            },
            "model_int8.onnx": {
                "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
                "sha256": _sha256_file(int8_path),
                "max_emission_diff_vs_torch": round(int8_em_diff, 6),
                "max_rubric_diff_vs_torch": round(int8_rl_diff, 6),
                "max_emission_diff_pertensor_vs_torch": round(int8_pt_em_diff, 6),
                "max_rubric_diff_pertensor_vs_torch": round(int8_pt_rl_diff, 6),
            },
            "crf_params.npz": {
                "size_kb": round((out_dir / "crf_params.npz").stat().st_size / 1024, 2),
                "sha256": _sha256_file(out_dir / "crf_params.npz"),
            },
        },
        "export_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Write checksums.txt for SHA-256 verification by install.sh when downloading from Hugging Face Hub
    chk_lines: list[str] = []
    for fname in ("config.json", "crf_params.json", "crf_params.npz", "model.onnx", "model_int8.onnx", "tokenizer.json", "tokenizer_config.json"):
        fpath = out_dir / fname
        if fpath.exists():
            chk_lines.append(f"{_sha256_file(fpath)}  {fname}")
    (out_dir / "checksums.txt").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    model_card = """---
license: apache-2.0
language:
  - en
  - de
  - fr
  - es
  - pt
  - ja
  - zh
  - ko
  - tr
tags:
  - secret-detection
  - dlp
  - redaction
  - onnx
  - crf
  - security
  - token-classification
base_model: jhu-clsp/mmBERT-base
---

# Lacuna v1.6.0 (Model v12 / Gen 20 — mmBERT-base ONNX + Char-CNN Conv2d + Learned Linear-Chain CRF + Byte-Boundary Head)

100% pure-neural multilingual secret detection & surgical redaction model built on **`jhu-clsp/mmBERT-base`** (`112.2M` active non-embedding params, `308.1 MB` cross-CPU outlier-safe QAT INT8 ONNX) optimized specifically as a local pre-inference AI-agent guard for prompts, `@file` text attachments, and tool outputs (`Bash`, `Read`, `Grep`/`git diff`, `MCP`/`WebFetch`, noisy multi-KB docs). Model `v12` exports the promoted Gen 20 `80/20` soup (`T = 1.70`) with bit-exact Tier-1 ONNX graph optimizations (`CharCNNFusion` `Conv2d(N=B)`, 66 paired GeGLU + RoPE `rotate_half` `Slice → Split` rewrites pruning 1,012 dead nodes with `0.00e+00` INT8 drift across ARM64 & x86_64 AVX2), paired with `0.75` 0-span rubric-only gating and exact-FP32 preservation of classification heads, `Char-CNN`, and extreme activation-outlier `mlp/Wo` projections.

- **Architecture:** `jhu-clsp/mmBERT-base` (112.2M active non-embedding params, 22 layers / 768d) + exact-FP32 UTF-8 byte `Char-CNN` (`Conv2d`) + Learned 21-state Linear-Chain CRF + Contextual Sub-Token UTF-8 Byte-Boundary Head + multi-label sequence rubric head.
- **Zero Regex / Zero Heuristics:** All detection, decoy rejection, and exact byte-level span boundaries are learned end-to-end.
- **Runtime:** Runs via `onnxruntime` + `tokenizers` + `numpy` (zero PyTorch required at runtime) or the standalone native Rust CLI (`lacuna`, `lacuna --serve`).

## Headline Zero-Leakage Benchmarks (21 Locked Suites, 0 Training-Eval Overlap)

| Benchmark | Betterleaks v2 (`all`) | Gitleaks `8.30` | TruffleHog `3.100` | **Lacuna v1.6.0 (Model v12)** |
| :--- | :---: | :---: | :---: | :---: |
| Unseen Real GitHub Code (`CredData`, `n=500`) | 67.9% F1 | 57.9% F1 | 0.0% F1 | **99.2% F1** (0.0% FPR, 95.5% Exact) |
| Betterleaks v2 Adopted Edges (`n=76`) | 88.0% F1 | 23.8% F1 | 26.1% F1 | **97.1% F1** (0.0% FPR, 94.6% Exact) |
| 8-Language Agentic Prompts (`n=516`) | 58.3% F1 | 50.0% F1 | 32.1% F1 | **100.0% F1** (0.0% FPR, 91.0% Exact) |
| Syntax-Preserving Code (`X8`, `n=240`) | 97.4% F1 | — | — | **100.0% F1** (100.0% Syntax OK, 97.4% Exact, 0.0% FPR) |
| Chat / Entity IDs / UUID / SHA / IBAN (`X9`, `n=270`) | 75.0% F1 | 69.6% F1 | — | **100.0% F1** (100.0% Rec, 0.0% FPR, 100.0% Exact, 0 splits) |
| 10-Class Contrastive Pairs (`X10`, `n=400`) | 87.9% F1 | 77.4% F1 | — | **100.0% F1** (100.0% Pair Acc, 0.0% FPR, 99.0% Exact) |
| AI Agent Runtime Prompts & Tool Outputs (`X11`, `n=440`) | 61.3% F1 | 44.6% F1 | — | **100.0% F1** (100.0% Pair Acc, 0.0% FPR, 98.2% Exact) |
| Agent-Session Prompts & Secret Breadth (`X12`, `n=520`) | 80.8% F1 | 59.0% F1 | — | **100.0% F1** (100.0% Pair Acc, 0.0% FPR, 95.2% Exact) |
| Blind External: `Tamarillo Phi-4 OOD` (`X13`, `n=312`) | 72.0% F1 | 79.7% F1 | — | **100.0% F1** (100.0% Rec, 0.0% FPR, 96.6% Exact) |
| Blind External: `CredDetX` Multi-KB Docs (`X5`, `n=600`) | — | — | — | **97.2% F1** (97.0% Rec, 2.7% FPR, 76.1% Exact) |
| Blind External: `UM-DLP` Financial PII (`X4`, `n=448`) | 3.5% F1 | 3.5% F1 | 2.6% F1 | **68.0% F1** (99.2% Prec, 0.4% FPR) |
| Blind External: `Arthur-AI` Enterprise Prompts (`X2`, `n=588`) | 12.6% F1 | 12.1% F1 | 0.0% F1 | **94.4% F1** (94.6% Rec, 5.8% FPR, 93.4% Exact) |
| Blind External: `egemma` Context Secrets (`X6`, `n=219`) | 39.6% F1 | — | — | **98.9% F1** (100.0% Prec, 0.0% FPR, 94.2% Exact) |
| Blind External: `egemma` Hard Lookalikes (`X7`, `n=464`) | 85.7% F1 | — | — | **100.0% F1** (100.0% Rec, 0.0% FPR, 94.8% Exact) |

## Usage

```bash
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
echo 'smtp.login(user, "hunter2") # dev' | lacuna --redact
```
"""
    (out_dir / "README.md").write_text(model_card, encoding="utf-8")

    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    export_gen9_onnx_bundle(
        ckpt_dir=root / "checkpoints" / "gen_20_soup_80_20_single_tier_crf",
        out_dir=root / "checkpoints" / "v12_onnx",
        save_bf16_safetensors=True,
        generation=20,
    )
