"""Cosine similarity for finite, nonzero vectors."""

import math
from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("向量必须非空且维度相同。")
    unit_vectors = []
    for vector in (a, b):
        if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in vector):
            raise ValueError("向量必须由有限实数组成。")
        scale = max(map(abs, vector))
        if scale == 0:
            raise ValueError("向量范数必须非零。")
        scaled = [x / scale for x in vector]
        norm = math.hypot(*scaled)
        unit_vectors.append([x / norm for x in scaled])
    dot = math.fsum(x * y for x, y in zip(*unit_vectors, strict=True))
    return min(1.0, max(-1.0, dot))
