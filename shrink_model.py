"""Makes an exported colophon_model.npz smaller without training again: the text summary's directions (by far the
largest part) kept as float16, the text models' weights and idf as float32. The boxes stay the same; the lines'
probabilities move by about 1e-4 at most. Needs colophon_model.py from 8 December 2026 or later to read it.

    python shrink_model.py colophon_model.npz [smaller.npz]
"""

import json
import sys
from pathlib import Path

import numpy as np


def shrink(source, target):
    with np.load(source, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    spec = json.loads(bytes(arrays["__json__"]).decode("utf-8"))
    to16, to32 = set(), set()
    tools = spec.get("text_tools")
    if tools:
        to16.add(tools["components"])
        to32.update(tools[k]["idf"] for k in ("letters", "words", "marks") if tools[k].get("idf"))
    for seed in spec["seeds"]:
        to32.update(t["coef"] for t in seed["text"] or [])
    if spec.get("span_text"):
        to32.add(spec["span_text"]["coef"])
        if spec["span_text"]["vectorizer"].get("idf"):
            to32.add(spec["span_text"]["vectorizer"]["idf"])
    for name in to16:
        arrays[name] = arrays[name].astype(np.float16)
    for name in to32 - to16:
        arrays[name] = arrays[name].astype(np.float32)
    np.savez_compressed(target, **arrays)
    print(f"{target}: {Path(source).stat().st_size / 1e6:.0f} MB -> {Path(target).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    source = Path(sys.argv[1])
    shrink(source, Path(sys.argv[2]) if len(sys.argv) > 2 else source.with_name(source.stem + "_small.npz"))
