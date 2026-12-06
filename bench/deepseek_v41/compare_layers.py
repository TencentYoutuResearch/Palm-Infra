"""Compare last-token layer residuals from a single V4.1 prefill."""
import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("actual_dir", type=Path)
args = parser.parse_args()
with np.load(args.reference) as reference:
    paths = sorted(args.actual_dir.glob("raw_*_op_131.f32"),
                   key=lambda p: int(p.stem.split("_")[1]))
    if len(paths) != 80 or len(reference.files) != 40:
        parser.error(f"expected 80 HC_POST nodes and 40 reference layers, got {len(paths)} and {len(reference.files)}")
    print("layer,node,relative_l2,cosine,max_abs")
    for layer, path in enumerate(paths[1::2]):
        expected = reference[f"layer_{layer}"].astype(np.float64)
        actual = np.fromfile(path, dtype="<f4").astype(np.float64).reshape(expected.shape)
        x, y = expected[-1], actual[-1]
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        if not nx or not ny or not np.isfinite(y).all() or not np.isfinite(x).all():
            parser.error(f"invalid residual at layer {layer}")
        print(f"{layer},{int(path.stem.split('_')[1])},{np.linalg.norm(y-x)/nx:.8g},"
              f"{np.dot(x,y)/(nx*ny):.8g},{np.max(np.abs(y-x)):.8g}")
