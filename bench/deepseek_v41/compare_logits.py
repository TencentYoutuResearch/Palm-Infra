"""Compare full vocabulary logits for fixed prefill/decode positions."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("actual", type=Path)
parser.add_argument("--start-position", type=int, required=True)
args = parser.parse_args()
vocabulary = 129280
reference = np.fromfile(args.reference, dtype="<f4").astype(np.float64).reshape(-1, vocabulary)
actual = np.fromfile(args.actual, dtype="<f4").astype(np.float64).reshape(-1, vocabulary)
if reference.shape != actual.shape or not reference.size:
    parser.error(f"logit shapes do not match: {reference.shape}, {actual.shape}")
if not np.isfinite(reference).all() or not np.isfinite(actual).all():
    parser.error("non-finite logits")
print("position,reference_top1,actual_top1,top5_overlap,relative_l2,max_abs,cosine")
for pos, (r, a) in enumerate(zip(reference, actual), args.start_position):
    top_r, top_a = set(np.argpartition(r, -5)[-5:]), set(np.argpartition(a, -5)[-5:])
    nr, na = np.linalg.norm(r), np.linalg.norm(a)
    if not nr or not na:
        parser.error("empty logit signal")
    print(f"{pos},{r.argmax()},{a.argmax()},{len(top_r & top_a)},"
          f"{np.linalg.norm(a-r)/nr:.8g},{np.max(np.abs(a-r)):.8g},{np.dot(r,a)/(nr*na):.8g}")
