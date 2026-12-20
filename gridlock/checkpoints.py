"""Checkpoints are plain .npz files: one array per parameter, keyed by its path in the Flax parameter tree
("params/Conv_0/kernel", ...), plus "__arch__" ("tree" or "conv"). No pickle, so loading runs no code."""
import numpy as np


def save(path, params, arch):
    flat = {}

    def walk(d, prefix):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{prefix}{k}/")
            else:
                flat[f"{prefix}{k}"] = np.asarray(v)
    walk(params, "")
    np.savez(path, __arch__=np.array(arch), **flat)


def load(path):
    """Returns (params, arch)."""
    z = np.load(path)
    params = {}
    for key in z.files:
        if key == "__arch__":
            continue
        d = params
        *parents, leaf = key.split("/")
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = z[key]
    return params, str(z["__arch__"])
