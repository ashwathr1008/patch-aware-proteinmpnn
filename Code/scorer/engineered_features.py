"""Per-order output features reconstructed from the original 149-channel cache.

The frozen decoder cache stores the actual input to ProteinMPNN's ``W_out`` and
the placed-residue one-hot. Applying that same frozen projection reconstructs all
21 log probabilities (including X), without another encoder/decoder pass.

Layout: decoder128, identity21, log-probability21, log p(placed), entropy,
placed-minus-best margin. The last channel is ``logp(placed) - max(logp)``;
it is NOT a top-one-minus-top-two margin. No channel is standardized. Each
arrangement/order remains separate; the existing trainer chooses training orders
and averages eight head predictions at evaluation exactly as before.
"""
import torch
from torch import nn
from torch.nn import functional as F

from scorer.predictor import VOCABULARY
from scorer.train_local_heads import LocalFeatureBank

BASE_WIDTH = 149
ENGINEERED_WIDTH = 173
CHANNELS = {
    "decoder": [0, 128],
    "identity": [128, 149],
    "log_probabilities": [149, 170],
    "log_probability_placed": 170,
    "entropy": 171,
    "placed_minus_best_margin": 172,
}


class FrozenEngineeredFeatures(nn.Module):
    """Append 24 raw float32 features; padding becomes exactly zero.

    Projection buffers are detached copies, never optimizer parameters. Strict
    input checks prevent accidentally augmenting a fused, reduced-precision or
    differently ordered cache. The vocabulary is pinned by the source extractor.
    """

    def __init__(self, projection):
        super().__init__()
        if tuple(projection.weight.shape) != (21, 128) or projection.bias is None:
            raise ValueError("Expected the frozen ProteinMPNN 128-to-21 projection")
        if tuple(projection.bias.shape) != (21,):
            raise ValueError("Expected 21 frozen projection biases")
        if projection.weight.dtype != torch.float32 or projection.bias.dtype != torch.float32:
            raise ValueError("Frozen projection must use float32")
        if not bool(torch.isfinite(projection.weight).all() and torch.isfinite(projection.bias).all()):
            raise ValueError("Nonfinite frozen projection")
        self.register_buffer("weight", projection.weight.detach().clone())
        self.register_buffer("bias", projection.bias.detach().clone())
        self.eval()

    @torch.no_grad()
    def forward(self, vectors, mask):
        if vectors.ndim != 3 or vectors.shape[-1] != BASE_WIDTH:
            raise ValueError("Expected [batch, positions, 149] cached features")
        if mask.shape != vectors.shape[:2] or mask.device != vectors.device:
            raise ValueError("Mask shape/device must match cached features")
        if vectors.dtype != torch.float32 or self.weight.dtype != torch.float32:
            raise ValueError("Cached features and projection must use float32")
        if vectors.device != self.weight.device:
            raise ValueError("Cached features and projection must use the same device")
        if not bool(torch.isfinite(mask).all() and ((mask == 0) | (mask == 1)).all()):
            raise ValueError("Mask must contain finite binary values")
        valid = mask.bool()
        if vectors.shape[0] == 0 or bool((valid.sum(1) == 0).any()):
            raise ValueError("Cannot augment an empty chain or batch")
        # Padding may contain arbitrary values; eliminate it before projection so
        # NaNs or infinities there cannot contaminate masked pooling downstream.
        clean = vectors.masked_fill(~valid.unsqueeze(-1), 0.)
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("Nonfinite features at a valid residue")
        identities = clean[..., 128:149]
        if not bool(((identities == 0) | (identities == 1)).all()) or not torch.equal(
                identities.sum(-1), valid.to(identities.dtype)):
            raise ValueError("Expected one placed-residue one-hot at every valid position")
        if bool(identities[..., -1].any()):
            raise ValueError("Placed residues must be canonical amino acids, not X")
        logp = F.log_softmax(F.linear(clean[..., :128], self.weight, self.bias), dim=-1)
        placed = (logp * identities).sum(-1, keepdim=True)
        entropy = -(logp.exp() * logp).sum(-1, keepdim=True)
        margin = placed - logp.max(-1, keepdim=True).values
        result = torch.cat((clean, logp, placed, entropy, margin), dim=-1)
        result.masked_fill_(~valid.unsqueeze(-1), 0.)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("Nonfinite engineered features")
        return result


class EngineeredDecoder(nn.Module):
    """173-wide frozen extractor view for the unchanged training function.

    Build ``FeatureCache`` with the original extractor, not this view. This view
    provides the head width and frozen-model checks to ``fit_one``; its forward
    is also useful for direct upstream parity checks.
    """

    def __init__(self, extractor):
        super().__init__()
        if extractor.width != BASE_WIDTH or extractor.vocabulary != VOCABULARY:
            raise ValueError("Expected the pinned 149-channel ProteinMPNN extractor")
        self.extractor = extractor
        self.augmentation = FrozenEngineeredFeatures(extractor.model.W_out)
        self.requires_grad_(False)
        self.train(False)

    @property
    def model(self):
        return self.extractor.model

    @property
    def vocabulary(self):
        return self.extractor.vocabulary

    @property
    def width(self):
        return ENGINEERED_WIDTH

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, features, sequences, order):
        vectors, mask = self.extractor(features, sequences, order)
        return self.augmentation(vectors, mask), mask


class EngineeredFeatureBank(LocalFeatureBank):
    """Keep the original cache/LRU and append features just before head scoring.

    The parent class retains grouping by parent and order, sequence deduplication,
    local-region gathering, padding and endpoint orientation. Only its final head
    call is wrapped. Thus no second 173-channel disk or memory cache is needed.
    """

    width = ENGINEERED_WIDTH

    def __init__(self, cache, parents, orders, device, memory_gib=4,
                 store_device="cpu", projection=None):
        if cache.extractor.width != BASE_WIDTH or cache.extractor.vocabulary != VOCABULARY:
            raise ValueError("EngineeredFeatureBank requires the original 149-channel cache")
        if projection is None:
            projection = cache.extractor.model.W_out
        super().__init__(cache, parents, orders, device, memory_gib, store_device)
        self.augmentation = FrozenEngineeredFeatures(projection).to(device)

    def predict(self, head, pairs, indices, head_name):
        def score_augmented(vectors, mask):
            return head(self.augmentation(vectors, mask), mask)
        return super().predict(score_augmented, pairs, indices, head_name)
