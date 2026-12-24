# -*- coding: utf-8 -*-
"""Prepare the YOLOv7 ONNX export for the browser demo.

1. Replace the ScatterND-based box decoding of the Detect head with
   Slice + Concat. The math is identical, but ONNX Runtime Web's WebGPU
   backend returns all zeros for the ScatterND version.
2. Store float32 weights as float16 and Cast them back to float32 at load
   time. Compute stays fp32 (ORT folds the Casts when the session is
   created); the file is about half the size, below GitHub's 100 MB limit.

Usage:
    python prepare_web_model.py <in.onnx> <out.onnx> [--check]

--check runs both models with onnxruntime (CPU) on random input and
reports the largest score difference.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def remove_scatternd(m):
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    final = next(n for n in g.node if g.output[0].name in n.output)
    assert final.op_type == "Concat", final.op_type

    starts = numpy_helper.from_array(np.array([4], np.int64), "web_rest_start")
    ends = numpy_helper.from_array(np.array([2**31 - 1], np.int64), "web_rest_end")
    axes = numpy_helper.from_array(np.array([-1], np.int64), "web_rest_axis")
    g.initializer.extend([starts, ends, axes])

    def skip_transposes(name):
        # 匯出器會在 ScatterND 前後插入成對的 Transpose（版本不同，串法也不同）
        while name in prod and prod[name].op_type == "Transpose":
            name = prod[name].input[0]
        return name

    new_nodes = []
    for k, name in enumerate(final.input):
        reshape = prod[name]                                   # Reshape -> [1, -1, no]
        sc2 = prod[skip_transposes(reshape.input[0])]          # ScatterND writes wh
        sc1 = prod[skip_transposes(sc2.input[0])]              # ScatterND writes xy
        assert sc1.op_type == sc2.op_type == "ScatterND", (sc1.op_type, sc2.op_type)
        wh = skip_transposes(sc2.input[2])                     # wh in the sigmoid layout
        xy = skip_transposes(sc1.input[2])
        sig = skip_transposes(sc1.input[0])                    # sigmoid output [1, na, ny, nx, no]
        assert prod[sig].op_type == "Sigmoid", prod[sig].op_type

        # wh was sliced from the xy-updated tensor; channels 2:4 are untouched
        # by the xy scatter, so read them from the sigmoid output directly.
        after_xy = {o for n in g.node if n.op_type == "Transpose" and n.input[0] == sc1.output[0] for o in n.output}
        for n in g.node:
            if n.op_type == "Slice" and n.input[0] in after_xy:
                n.input[0] = sig

        rest = f"web_rest_{k}"
        cat = f"web_decoded_{k}"
        new_nodes.append(helper.make_node("Slice", [sig, starts.name, ends.name, axes.name], [rest], name=rest))
        new_nodes.append(helper.make_node("Concat", [xy, wh, rest], [cat], axis=-1, name=cat))
        reshape.input[0] = cat

    # insert the new nodes right before the final reshapes, then prune dead nodes
    nodes = list(g.node)
    idx = min(i for i, n in enumerate(nodes) if n.op_type == "Reshape" and n.output[0] in final.input)
    nodes[idx:idx] = new_nodes
    needed = {o.name for o in g.output}
    keep = []
    for n in reversed(nodes):
        if any(o in needed for o in n.output):
            keep.append(n)
            needed.update(i for i in n.input if i)
    keep.reverse()
    del g.node[:]
    g.node.extend(keep)
    live = [t for t in g.initializer if t.name in needed]
    del g.initializer[:]
    g.initializer.extend(live)
    return m


def fp16_weights(m):
    g = m.graph
    new_inits, casts = [], []
    for t in g.initializer:
        arr = numpy_helper.to_array(t)
        if arr.dtype == np.float32 and arr.size >= 16:
            h = numpy_helper.from_array(arr.astype(np.float16), t.name + "_fp16")
            new_inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [t.name], to=TensorProto.FLOAT, name=t.name + "_cast"))
        else:
            new_inits.append(t)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    return m


def check(a_path, b_path):
    import onnxruntime as ort
    a = ort.InferenceSession(a_path, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(b_path, providers=["CPUExecutionProvider"])
    shape = [d if isinstance(d, int) else 1 for d in a.get_inputs()[0].shape]
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        x = rng.random(shape, dtype=np.float32)
        oa = a.run(None, {a.get_inputs()[0].name: x})[0]
        ob = b.run(None, {b.get_inputs()[0].name: x})[0]
        assert oa.shape == ob.shape, (oa.shape, ob.shape)
        sa, sb = oa[..., 4:5] * oa[..., 5:], ob[..., 4:5] * ob[..., 5:]
        worst = max(worst, float(np.abs(sa - sb).max()))
    print(f"output {oa.shape}, max score diff {worst:.5f}")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    m = onnx.load(src)
    # 有些匯出方式的解碼本來就是 Concat，沒有 ScatterND，不必改寫
    if any(n.op_type == "ScatterND" for n in m.graph.node):
        m = remove_scatternd(m)
    m = fp16_weights(m)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"saved {dst}: {len(m.graph.node)} nodes, ops {ops}")
    if "--check" in sys.argv:
        check(src, dst)


if __name__ == "__main__":
    main()
