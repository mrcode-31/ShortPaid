"""Store the large weights of a model in half precision, so that the download stays under 500 MB.

A Cast to full precision follows each one. ONNX Runtime folds it when it loads the model, so speed and memory do not change.
usage: shrink_models.py models/reranker/model.onnx [more models]
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def shrink(path, least=100_000):
    m = onnx.load(path)
    g, casts = m.graph, []
    for i, w in enumerate(g.initializer):
        if w.data_type != TensorProto.FLOAT or np.prod(w.dims) < least:
            continue
        name, half = w.name, numpy_helper.to_array(w).astype(np.float16)
        assert np.isfinite(half).all(), name
        g.initializer[i].CopyFrom(numpy_helper.from_array(half, name + "_half"))
        casts.append(helper.make_node("Cast", [name + "_half"], [name], name=name + "_cast", to=TensorProto.FLOAT))
    nodes = [*casts, *g.node]
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return len(casts)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, shrink(path), "weights halved")
