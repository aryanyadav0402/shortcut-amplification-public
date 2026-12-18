"""Which weights a checkpoint changed relative to the base model.

In bfloat16 a weight has 8 significant bits, so it can only move in steps of 1/128 to 1/256 of its own size. An
optimizer step smaller than half that spacing is rounded away when the weight is written back. Counting changed
weights by the size of the base weight shows how much of the model a run actually trained.
"""
import torch

# bin edges on |base weight|: [0, 1e-5), [1e-5, 1e-4), ..., [1e-1, 1), [1, inf)
EDGES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
# among changed weights, the size of the change in units of the bfloat16 spacing at the base value
STEP_EDGES = [1.5, 2.5, 4.5]      # bins: one step, two steps, three or four, more


def bf16_spacing(x):
    """Distance between neighbouring bfloat16 values at |x| (for x != 0)."""
    _, exp = torch.frexp(x.abs())                 # |x| = m * 2**exp with m in [0.5, 1)
    return torch.ldexp(torch.ones_like(x), exp - 8)


def delta_counts(base, ckpt):
    """Per magnitude bin of the base tensor: how many entries, and how many differ in the checkpoint.
    Also how large the changes are, in bfloat16 steps (entries whose base value is zero are left out of that)."""
    a, b = base.float().flatten(), ckpt.float().flatten()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(base.shape)} vs {tuple(ckpt.shape)}")
    changed = a != b
    bins = torch.bucketize(a.abs(), torch.tensor(EDGES), right=True)
    nb = len(EDGES) + 1
    out = {"n": torch.bincount(bins, minlength=nb).tolist(),
           "changed": torch.bincount(bins[changed], minlength=nb).tolist()}
    nz = changed & (a != 0)
    steps = (b[nz] - a[nz]).abs() / bf16_spacing(a[nz])
    out["steps"] = torch.bincount(torch.bucketize(steps, torch.tensor(STEP_EDGES)),
                                  minlength=len(STEP_EDGES) + 1).tolist()
    return out


def add_counts(total, part):
    """Accumulate delta_counts results over tensors."""
    if total is None:
        return {k: list(v) for k, v in part.items()}
    return {k: [x + y for x, y in zip(total[k], part[k])] for k in total}


def delta_counts_both(base, ckpt):
    """(counts in the checkpoint's own dtype, counts after casting the checkpoint to bfloat16, which is what the
    sampler sees). A bfloat16 checkpoint is its own cast, so both are the same object."""
    own = delta_counts(base, ckpt)
    return own, (own if ckpt.dtype == torch.bfloat16 else delta_counts(base, ckpt.to(torch.bfloat16)))


def summarize(c):
    n, ch = sum(c["n"]), sum(c["changed"])
    return {"n": n, "changed": ch, "frac_changed": ch / n if n else None, "by_base_magnitude": {
        "edges": EDGES, "n": c["n"], "changed": c["changed"],
        "frac_changed": [x / y if y else None for x, y in zip(c["changed"], c["n"])]},
        "change_size_in_bf16_steps": {"bins": ["1", "2", "3-4", "5+"], "count": c["steps"]}}


def count_sections(own, own_groups, cast, cast_groups, ckpt_dtypes):
    """The weight report's counts. `all` and `groups` are the counts in the checkpoint's own dtype, with the keys the
    October reports have. `after_bf16_cast` (the same two keys, counted after the cast to bfloat16) is added only
    when some checkpoint tensor is not already bfloat16, so a bfloat16 checkpoint's report is unchanged."""
    out = {"all": summarize(own) if own else None, "groups": {g: summarize(c) for g, c in sorted(own_groups.items())}}
    if cast and set(ckpt_dtypes) != {"torch.bfloat16"}:
        out["after_bf16_cast"] = {"all": summarize(cast),
                                  "groups": {g: summarize(c) for g, c in sorted(cast_groups.items())}}
    return out
