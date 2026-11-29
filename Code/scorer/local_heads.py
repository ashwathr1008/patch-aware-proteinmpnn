"""Main-spec 149-channel whole-chain, local-mean and local-attention readouts.

Both mean heads use Vani's unchanged StabilityHead. Locality is implemented by
gathering the two exchanged positions and their eight nearest CA neighbours.
No channel standardization or additional probability channels are introduced.
"""
import math

import torch
from torch import nn
from scorer.predictor import StabilityHead

HEADS = ("whole_chain_mean", "local_mean", "local_attention")


def local_region(coordinates, reference, variant, neighbours=8):
    if len(reference) != len(variant) or len(reference) != len(coordinates):
        raise ValueError("Sequence/backbone length mismatch")
    changed = [i for i, (a, b) in enumerate(zip(reference, variant)) if a != b]
    if len(changed) != 2:
        raise ValueError("Exactly two changed positions required")
    i, j = changed
    if reference[i] != variant[j] or reference[j] != variant[i]:
        raise ValueError("Changed identities must exchange positions")
    if any(len(residue) != 4 or any(len(atom) != 3 or any(not math.isfinite(x) for x in atom)
                                   for atom in residue) for residue in coordinates):
        raise ValueError("Four finite backbone atoms required at every position")
    alpha = [residue[1] for residue in coordinates]
    distances = [(min(sum((a - b) ** 2 for a, b in zip(point, alpha[k])) for k in changed), position)
                 for position, point in enumerate(alpha) if position not in changed]
    nearest = [position for _, position in sorted(distances)[:neighbours]]
    return changed, sorted(changed + nearest)


class LocalAttentionHead(StabilityHead):
    """One four-head attention block after the same two-layer residue MLP."""
    def __init__(self, width, hidden=64, heads=4):
        super().__init__(width, hidden)
        if hidden % heads:
            raise ValueError("Hidden width must be divisible by attention heads")
        self.heads, self.per_head = heads, hidden // heads
        self.query, self.key, self.value = (nn.Linear(hidden, hidden) for _ in range(3))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, features, mask):
        if bool((mask.sum(1) <= 0).any()):
            raise ValueError("Cannot pool an empty region")
        values = self.residue_mlp(features)
        batch, length, hidden = values.shape
        def split(tensor):
            return tensor.reshape(batch, length, self.heads, self.per_head).transpose(1, 2)
        q, k, v = (split(layer(values)) for layer in (self.query, self.key, self.value))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.per_head)
        scores = scores.masked_fill(~mask[:, None, None, :].bool(), float("-inf"))
        attended = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, hidden)
        combined = self.norm(values + attended)
        pooled = (combined * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.output(pooled).squeeze(-1)


def build_head(name, width, hidden=64, heads=4):
    if name in ("whole_chain_mean", "local_mean"):
        return StabilityHead(width, hidden)
    if name == "local_attention":
        return LocalAttentionHead(width, hidden, heads)
    raise ValueError("Unknown head: " + name)
