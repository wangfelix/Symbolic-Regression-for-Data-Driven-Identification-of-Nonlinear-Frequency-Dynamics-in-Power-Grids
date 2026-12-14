"""Portable experiment summaries. JSON uses null for undefined scores."""

import json
import math
from numbers import Integral, Real


def plain_values(value):
    if isinstance(value, dict):
        return {key: plain_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain_values(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if hasattr(value, "tolist"):
        return plain_values(value.tolist())
    return value


def write_summary(summary, stream, indent=2):
    json.dump(plain_values(summary), stream, indent=indent, allow_nan=False)
    stream.write("\n")
