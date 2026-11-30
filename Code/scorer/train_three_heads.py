"""Fit the spec's three heads on one shared frozen decoder-state cache and compare them.

All three read the same `[arrangements, L, 149]` tensor and the same folds, seeds and sampled
pairs, so the differences between them are the pooling region and the attention block, not the
data. The frozen full-chain likelihood is carried alongside as the external reference.

The prespecified contrasts, in the spec's order:

    learned vs frozen        does fitting a stability readout help at all
    local_mean vs whole_chain_mean   does restricting the readout to the patch help
    local_attention vs local_mean    does letting local residues interact again help

The second is the one this experiment exists for, and it is the best powered: both arms share
identical features, identical folds and the same parameter count, differing only in a mask.
"""

import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import three_heads as th  # noqa: E402
from train_patch_head import (  # noqa: E402
    TIE, bootstrap_family_difference, endpoint_block, family_macro_accuracy, flat_accuracy,
    compare, margin, paired_sign_test, partition, per_domain_spearman,
    subsample_digest, subsample_within_family)

STATE_CHANNELS = 128   # decoder hidden width
IDENTITY_CHANNELS = 21  # one-hot of the placed residue, immediately after the state
NESTING_CHANNEL = STATE_CHANNELS + IDENTITY_CHANNELS + 21  # log p(placed), if present


def is_continuous(original):
    """Whether an original channel index is continuous rather than part of the one-hot.

    Classification by original index, not by position. The identity one-hot occupies
    channels 128..148 of the extracted tensor; everything below it is decoder state and
    everything above it is a log-probability, an entropy or a margin. Deciding this from the
    original index is what lets a column slice drop the state or the one-hot entirely and
    still standardise the right columns.
    """
    return not (STATE_CHANNELS <= original < STATE_CHANNELS + IDENTITY_CHANNELS)


def continuous_channels(width, selection=None):
    """Positions to standardise, in the (possibly sliced) tensor of this width.

    The 21-dim identity one-hot is left alone -- dividing a one-hot by its own standard
    deviation amplifies rare amino acids whose variance is near zero and buys nothing.
    Everything else (the decoder state, the log-probability vector, log p(placed), entropy
    and the margin) is continuous and is scaled.

    `selection` is the list of ORIGINAL channel indices the tensor was sliced down to. With
    it, positions are classified by where each channel came from, so an arbitrary slice --
    the three summaries alone, the sequence block alone -- is handled correctly. Without it
    the tensor is unsliced and position equals original index.
    """
    if selection is None:
        return [c for c in range(width) if is_continuous(c)]
    if len(selection) != width:
        raise ValueError("selection of %d channels does not match width %d"
                         % (len(selection), width))
    return [position for position, original in enumerate(selection)
            if is_continuous(original)]


# The C152 arm: everything the 149-channel ablation had, plus the three scalar summaries but
# not the 21-dim amino-acid log-probability vector. If the summaries alone recover most of the
# 173-vs-149 gain, the gain is about sequence confidence rather than about which residue the
# model preferred -- a much simpler story, and a much cheaper feature set.
#
# This slice is chosen so the layout invariant `continuous_channels` depends on still holds:
# dropping 149:170 keeps the identity one-hot at 128:149 and lands the three summaries
# immediately after it, exactly where a 152-wide tensor expects continuous channels to start.
CHANNEL_SETS = {
    # 149 + the three scalar summaries: is the gain sequence confidence or residue identity?
    "c152": (list(range(STATE_CHANNELS + IDENTITY_CHANNELS))
             + list(range(NESTING_CHANNEL, NESTING_CHANNEL + 3))),
    # The three summaries ALONE -- no decoder state, no identity. c152 showed the summaries
    # carry the whole 24-channel gain; this asks the harder question of whether the 128-dim
    # decoder state contributes anything once they are present. If three channels match the
    # frozen reference, the patch-aware readout is doing no work at all.
    "s3": list(range(NESTING_CHANNEL, NESTING_CHANNEL + 3)),
    # The whole sequence-conditioned block alone: the 21-dim log-probability vector plus the
    # three summaries, still with no decoder state. Separates "the summaries suffice" from
    # "anything sequence-conditioned suffices".
    "s24": list(range(STATE_CHANNELS + IDENTITY_CHANNELS, NESTING_CHANNEL + 3)),
}


def parse_channels(spec, width):
    """A named channel set, or an explicit `0-148,170-172` style list.

    Validated hard rather than clipped. A silently truncated or reordered channel list would
    still train and still publish plausible numbers, while standardising the wrong columns.
    """
    if spec in CHANNEL_SETS:
        channels = list(CHANNEL_SETS[spec])
    else:
        channels = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part.lstrip("-"):
                start, stop = part.split("-", 1)
                channels.extend(range(int(start), int(stop) + 1))
            else:
                channels.append(int(part))
    if not channels:
        raise ValueError("Empty channel selection: %r" % spec)
    if sorted(channels) != channels or len(set(channels)) != len(channels):
        raise ValueError("Channels must be strictly increasing and unique: %r" % spec)
    if channels[0] < 0 or channels[-1] >= width:
        raise ValueError("Channel selection %r outside a %d-channel tensor" % (spec, width))
    # No constraint on WHICH channels are kept any more: `continuous_channels` classifies
    # them by original index, so dropping the decoder state or the one-hot is safe. The
    # strictly-increasing and in-range checks above still stand, because the slice has to be
    # order-preserving for `ChannelSlice` to be a view and for the selection to line up with
    # the standardiser's positions.
    return channels


class ChannelSlice:
    """A read-only, column-sliced view of the arrangement tensor.

    Presented as a view rather than applied at each use site so that everything downstream --
    `fit_channel_standardizer`, `gather`, `DeviceCache`, `head.build` via `states.shape[2]` --
    sees a tensor of the sliced width and needs no knowledge of the slice. The three indexing
    forms the driver uses (a scalar arrangement, a `[row, :length, :]` block, and a
    `[start:stop]` chunk) all pass through.
    """

    def __init__(self, states, channels):
        self.states = states
        self.channels = list(channels)
        self.shape = (states.shape[0], states.shape[1], len(self.channels))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        import numpy
        return numpy.asarray(self.states[key])[..., self.channels]


def load_cohort(states_path, lengths_path, contrasts_path, frozen_path, resolved_only=True):
    import numpy
    states = numpy.load(states_path, mmap_mode="r")
    lengths = numpy.load(lengths_path)
    rows = []
    with Path(contrasts_path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if resolved_only and row["resolved"] != "True":
                continue
            if float(row["d"]) == 0.0:
                continue
            rows.append({
                "contrast_id": row["contrast_id"], "domain": row["domain"],
                "family": row["family"], "split": row["split"],
                "row_a": int(row["row_a"]), "row_b": int(row["row_b"]),
                "d": float(row["d"]), "length": int(row["length"]),
                "region": [int(p) for p in row["region"].split()],
                "restores_wild_type": row["restores_wild_type"] == "True",
            })
    if frozen_path is not None:
        lookup = {}
        with Path(frozen_path).open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                lookup[row["contrast_id"]] = float(row["q_frozen"])
        rows = [r for r in rows if r["contrast_id"] in lookup]
        for row in rows:
            row["q_frozen"] = lookup[row["contrast_id"]]
    if not rows:
        raise ValueError("No eligible contrasts")
    # Numbered after every filter, because `DeviceCache` precomputes one pooling mask per
    # cohort row and indexes it by this number once `partition` has split the rows. Setting
    # it before the frozen-reference filter would leave holes and misalign every mask.
    for position, row in enumerate(rows):
        row["index"] = position
    return states, lengths, rows


def fit_channel_standardizer(states, lengths, rows, max_length):
    """Per-channel mean and scale over valid positions of training arrangements only.

    Only the decoder-state channels are rescaled. The trailing one-hot block is left alone:
    dividing a one-hot by its own standard deviation amplifies rare amino acids whose variance
    is near zero and buys nothing.
    """
    import numpy
    width = states.shape[2]
    # A ChannelSlice carries the original indices it kept; a raw mmap has none, and then
    # position is the original index.
    channels = numpy.asarray(continuous_channels(width, getattr(states, "channels", None)))
    used = sorted({r["row_a"] for r in rows} | {r["row_b"] for r in rows})
    sample = used[:: max(1, len(used) // 20000)]  # 20k arrangements is ample for the moments
    total = numpy.zeros(len(channels), dtype=numpy.float64)
    square = numpy.zeros(len(channels), dtype=numpy.float64)
    count = 0
    for row in sample:
        length = int(lengths[row])
        block = numpy.asarray(states[row, :length, :], dtype=numpy.float64)[:, channels]
        total += block.sum(axis=0)
        square += (block ** 2).sum(axis=0)
        count += length
    mean = total / count
    variance = numpy.maximum(square / count - mean ** 2, 0.0)
    scale = numpy.maximum(numpy.sqrt(variance), 1e-3)
    full_mean = numpy.zeros(width, dtype=numpy.float32)
    full_scale = numpy.ones(width, dtype=numpy.float32)
    full_mean[channels] = mean
    full_scale[channels] = scale
    return full_mean, full_scale


class DeviceCache:
    """The whole cohort resident on the compute device.

    The host path spends almost none of its time computing. Per optimizer step it makes 128
    separate `asarray` calls into a memory-mapped array, stacks them, standardises a
    3.2-million-element block on the CPU, rebuilds the pooling mask from region strings in a
    Python loop over the batch, and copies 12.7 MB to the device -- all to feed a
    15,360-parameter model whose forward pass takes microseconds. Measured GPU utilisation
    during the 25 November campaigns was 3%, at roughly 4.4 minutes per fit.

    The feature tensor is 197,010 x 72 x 173 float32 = 9.8 GB and the cards carry 48 GB, so it
    fits whole. With the states and one pooling mask per head resident, a step is two
    on-device `index_select` calls plus the standardisation: no host traffic, no Python per
    row, and the mask never rebuilt.

    The arithmetic is deliberately unchanged -- float32 subtract then divide, in that order,
    on the same inputs -- so the two paths agree bitwise. `test_device_cache.py` asserts that
    against the host path rather than trusting it.
    """

    # Bound the staging copy; the source is a 9.8 GB mmap and materialising it whole on the
    # host before the transfer would need a second 9.8 GB that buys nothing.
    CHUNK_ELEMENTS = 1 << 24

    def __init__(self, states, rows, max_length, heads, torch, device):
        import numpy
        self.torch, self.device, self.max_length = torch, device, max_length
        count, length, width = states.shape
        self.states = torch.empty((count, length, width), dtype=torch.float32, device=device)
        step = max(1, self.CHUNK_ELEMENTS // max(1, length * width))
        for start in range(0, count, step):
            stop = min(start + step, count)
            chunk = numpy.asarray(states[start:stop], dtype=numpy.float32)
            self.states[start:stop] = torch.from_numpy(chunk)
        regions = [r["region"] for r in rows]
        lengths = [r["length"] for r in rows]
        self.masks = {name: th.region_mask(regions, lengths, max_length, name).to(device)
                      for name in heads}

    def gather(self, rows, indices, side, head_name, mean, scale):
        torch = self.torch
        picked = [rows[i] for i in indices]
        arrangements = torch.tensor([r[side] for r in picked], dtype=torch.long,
                                    device=self.device)
        positions = torch.tensor([r["index"] for r in picked], dtype=torch.long,
                                 device=self.device)
        # mean/scale are re-uploaded each call rather than memoised. They are 173-element
        # float32 arrays, so the transfer is under a microsecond, and caching them by the
        # identity of the host array would be a correctness trap: `by_seed` is rebuilt every
        # fold, so a freed array's id can be reused by a different standardiser.
        mean_t = torch.as_tensor(mean, device=self.device)
        scale_t = torch.as_tensor(scale, device=self.device)
        raw = (self.states.index_select(0, arrangements) - mean_t) / scale_t
        return raw, self.masks[head_name].index_select(0, positions)


def gather(states, lengths, rows, indices, side, mean, scale, max_length, head_name, torch,
           device, cache=None):
    """Build (states, mask) for one side of a batch of contrasts."""
    if cache is not None:
        return cache.gather(rows, indices, side, head_name, mean, scale)
    import numpy
    picked = [rows[i] for i in indices]
    raw = numpy.stack([numpy.asarray(states[r[side]], dtype=numpy.float32) for r in picked])
    raw = (raw - mean) / scale
    mask = th.region_mask([r["region"] for r in picked], [r["length"] for r in picked],
                          max_length, head_name)
    return (torch.from_numpy(raw).to(device), mask.to(device))


def contrast_scores(head, states, lengths, rows, mean, scale, max_length, head_name,
                    torch, device, batch=256, cache=None):
    out = []
    head.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            index = list(range(start, min(start + batch, len(rows))))
            xa, ma = gather(states, lengths, rows, index, "row_a", mean, scale,
                            max_length, head_name, torch, device, cache)
            xb, mb = gather(states, lengths, rows, index, "row_b", mean, scale,
                            max_length, head_name, torch, device, cache)
            out.extend((head(xa, ma) - head(xb, mb)).cpu().tolist())
    return out


def assert_properties(head, states, lengths, rows, mean, scale, max_length, head_name,
                      torch, device, cache=None):
    """A/B reversal must negate q and an arrangement against itself must tie."""
    sample = rows[:128]
    index = list(range(len(sample)))
    xa, ma = gather(states, lengths, sample, index, "row_a", mean, scale, max_length,
                    head_name, torch, device, cache)
    xb, mb = gather(states, lengths, sample, index, "row_b", mean, scale, max_length,
                    head_name, torch, device, cache)
    head.eval()
    with torch.no_grad():
        forward = (head(xa, ma) - head(xb, mb))
        backward = (head(xb, mb) - head(xa, ma))
        same = (head(xa, ma) - head(xa, ma))
    worst = float((forward + backward).abs().max())
    if worst > 1e-3:
        raise RuntimeError("%s: A/B reversal does not negate q (%.3g)" % (head_name, worst))
    if float(same.abs().max()) > 1e-5:
        raise RuntimeError("%s: identical arrangements do not tie" % head_name)
    return worst


TOLERANCE = 1e-12
MAE_RESET = 0.001          # kcal/mol; the spec's patience-reset threshold for regression


def pair_mae(rows, q):
    """Pair-weighted mean absolute error in kcal/mol.

    `d` is stability(A) - stability(B) = -ddg, so |q - d| equals |(-q) - ddg|: regressing q
    onto d and reporting the error against ddg are the same number. The published prediction
    of ddg is -q.
    """
    return statistics.fmean(abs(value - row["d"]) for row, value in zip(rows, q))


def zero_predictor_mae(rows):
    """The energy reference: predict no change at all."""
    return statistics.fmean(abs(row["d"]) for row in rows)


class RankingSelection:
    """Save and reset together, on family-weighted accuracy, tie-broken by hinge loss."""

    def __init__(self):
        self.accuracy, self.loss = -1.0, float("inf")

    def measure(self, rows, q):
        accuracy, _ = family_macro_accuracy(rows, q)
        loss = statistics.fmean(max(0.0, margin(r["d"]) - (1 if r["d"] > 0 else -1) * v)
                                for r, v in zip(rows, q))
        return {"val_family_macro_accuracy": accuracy, "val_ranking_loss": loss,
                "val_mae": pair_mae(rows, q)}

    def improved(self, m):
        a, l = m["val_family_macro_accuracy"], m["val_ranking_loss"]
        return (a > self.accuracy + TOLERANCE
                or (abs(a - self.accuracy) <= TOLERANCE and l < self.loss))

    def accept(self, m):
        self.accuracy, self.loss = m["val_family_macro_accuracy"], m["val_ranking_loss"]
        return True      # for ranking, every save also resets patience


class RegressionSelection:
    """Save on any strictly lower validation MAE; reset patience only on a real gain.

    The spec keeps these two apart on purpose: a checkpoint is kept whenever the model is
    better at all, but the patience clock only restarts when MAE falls more than 0.001
    kcal/mol below the MAE at the last reset, and that reset value becomes the new
    reference. Collapsing them -- resetting on any improvement -- would let a run drift
    almost indefinitely on improvements too small to mean anything.
    """

    def __init__(self):
        self.best, self.reference = float("inf"), float("inf")

    def measure(self, rows, q):
        accuracy, _ = family_macro_accuracy(rows, q)
        return {"val_mae": pair_mae(rows, q), "val_family_macro_accuracy": accuracy,
                "val_ranking_loss": None}

    def improved(self, m):
        return m["val_mae"] < self.best

    def accept(self, m):
        self.best = m["val_mae"]
        if m["val_mae"] < self.reference - MAE_RESET:
            self.reference = m["val_mae"]
            return True
        return False


def make_sampler(train_rows, args, rng):
    """Batches of row indices, in whichever scheme the objective calls for.

    Ranking draws a parent uniformly and then a pair within it, with replacement, so that
    large parents do not dominate. Regression shuffles every training pair and consumes them
    without replacement, reshuffling when the pass runs out; the cursor is deliberately kept
    across epoch boundaries, since validation is indexed by cumulative optimizer step rather
    than by pass.
    """
    if args.objective == "ranking":
        by_domain = defaultdict(list)
        for index, row in enumerate(train_rows):
            by_domain[row["domain"]].append(index)
        domains = sorted(by_domain)

        def draw():
            return [rng.choice(by_domain[rng.choice(domains)])
                    for _ in range(args.batch_size)]
        return draw

    state = {"order": [], "cursor": 0}

    def draw():
        batch = []
        while len(batch) < args.batch_size:
            if state["cursor"] >= len(state["order"]):
                state["order"] = list(range(len(train_rows)))
                rng.shuffle(state["order"])
                state["cursor"] = 0
            take = min(args.batch_size - len(batch), len(state["order"]) - state["cursor"])
            batch.extend(state["order"][state["cursor"]:state["cursor"] + take])
            state["cursor"] += take
        return batch
    return draw


def fit(states, lengths, train_rows, val_rows, head_name, args, seed, mean, scale, torch,
        device, cache=None):
    # Seed BEFORE building the head. Built first, the head drew its initial weights from
    # whatever RNG state the process happened to hold: fresh entropy for the first fit of a
    # run, and thereafter a value determined by how many fits had already trained. Three
    # things followed. No published number could be reproduced from a fresh invocation.
    # Every number depended on its position in the head/seed/fold loop. And
    # `whole_chain_mean` and `local_mean` -- the same module under two masks, which is the
    # whole basis of the locality contrast -- did not start from the same weights, so that
    # comparison was not the mask-only test the spec claims it is. Seeding first makes each
    # (head, seed) start from identical weights regardless of loop position.
    torch.manual_seed(seed)
    head = th.build(head_name, states.shape[2], args.hidden).to(device)
    assert_properties(head, states, lengths, train_rows, mean, scale, args.max_length,
                      head_name, torch, device, cache)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    rng = random.Random(seed)
    draw = make_sampler(train_rows, args, rng)
    selection = (RegressionSelection() if args.objective == "regression"
                 else RankingSelection())

    best = {"accuracy": -1.0, "loss": float("inf"), "mae": float("inf"),
            "state": None, "epoch": 0}
    history, stale = [], 0
    # Exactly --max-steps updates per epoch, independent of how large the training split
    # is. The old `min(max_steps, len(train_rows) // batch_size)` coupled training length to
    # data size: at 50% three of the eight folds dropped to 399/308/338 steps and at 25%
    # every fold ran 154-222, so the data-scaling arm was confounded with undertraining in
    # the direction that flatters the thesis. The cap had no sampling justification either --
    # the sampler below draws WITH replacement, so an epoch is not a pass over a permutation
    # and `len(train_rows) // batch_size` means nothing. At full data the cap always bound
    # (the smallest fold gives 39542 // 64 = 617), so this leaves every full-data arm
    # bit-identical and changes only the curve arms.
    steps = max(1, args.max_steps)
    for epoch in range(1, args.epochs + 1):
        head.train()
        losses = []
        for _ in range(steps):
            index = draw()
            xa, ma = gather(states, lengths, train_rows, index, "row_a", mean, scale,
                            args.max_length, head_name, torch, device, cache)
            xb, mb = gather(states, lengths, train_rows, index, "row_b", mean, scale,
                            args.max_length, head_name, torch, device, cache)
            d = torch.tensor([train_rows[i]["d"] for i in index], device=device)
            m = torch.tensor([margin(train_rows[i]["d"]) for i in index], device=device)
            q = head(xa, ma) - head(xb, mb)
            # Regression predicts the signed energy change directly, so the error is
            # against d itself; ranking only needs the sign to clear a margin.
            loss = (((q - d) ** 2).mean() if args.objective == "regression"
                    else torch.clamp(m - torch.sign(d) * q, min=0).mean())
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        q_val = contrast_scores(head, states, lengths, val_rows, mean, scale,
                                args.max_length, head_name, torch, device, cache=cache)
        measured = selection.measure(val_rows, q_val)
        history.append({"epoch": epoch, "train_loss": statistics.fmean(losses), **measured})
        if selection.improved(measured):
            reset = selection.accept(measured)
            best = {"accuracy": measured["val_family_macro_accuracy"],
                    "loss": measured["val_ranking_loss"], "mae": measured["val_mae"],
                    "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
            if reset:
                stale = 0
            else:
                # Saved, but the gain was too small to restart the patience clock.
                stale += 1
        else:
            stale += 1
        if stale >= args.patience:
            break
    head.load_state_dict(best["state"])
    best["steps"] = steps
    return head, history, best


def run(args):
    import torch

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Fail rather than fall back. A silent demotion to the host path costs ~4.4 min/fit
    # instead of ~30 s, so a 72-fit arm would quietly miss the deadline on a driver hiccup
    # or a bad CUDA_VISIBLE_DEVICES; the numbers would be right and the schedule would not.
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no CUDA device is visible; pass "
                           "--device cpu to run on the host path deliberately")
    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    states, lengths, rows = load_cohort(args.states, args.lengths, args.contrasts,
                                        args.frozen)
    if args.channels:
        channels = parse_channels(args.channels, states.shape[2])
        states = ChannelSlice(states, channels)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    heads = [h for h in args.heads.split(",") if h.strip()]
    for name in heads:
        if name not in th.HEADS:
            raise ValueError("Unknown head: " + name)

    # One upload, reused by every fit in the process. `auto` keeps the host path on CPU,
    # where there is no transfer to amortise and a 9.8 GB resident copy would only consume
    # RAM. Resident mode changes no arithmetic; see `DeviceCache`.
    resident = args.resident == "on" or (args.resident == "auto" and device == "cuda")
    cache = (DeviceCache(states, rows, args.max_length, heads, torch, device)
             if resident else None)
    print(json.dumps({"device": device, "resident": bool(cache),
                      "arrangements": int(states.shape[0]),
                      "channels": int(states.shape[2]),
                      "channel_selection": args.channels or None,
                      "cohort_contrasts": len(rows)}), flush=True)

    folds = args.folds if args.folds > 1 else 1
    predictions, records, subsamples = [], [], []
    for fold_index in range(folds):
        if args.folds > 1:
            train_rows, val_rows, test_rows = partition(rows, folds, fold_index,
                                                        args.fold_seed)
        else:
            train_rows = [r for r in rows if r["split"] == "train"]
            val_rows = [r for r in rows if r["split"] == "val"]
            test_rows = [r for r in rows if r["split"] == "test"]
        if not (train_rows and val_rows and test_rows):
            raise ValueError("Empty partition in fold %d" % fold_index)

        # The subsample is drawn per seed, so the three seeds give three independent
        # draws and the curve gets a variance estimate. The standardiser is fitted
        # per draw rather than once per fold: fitting it on the full split while the
        # fits saw a subsample would leak full-data moments into the small-data arm.
        # At fraction 1.0 the draw is the identity, so this reproduces the published
        # per-fold behaviour exactly. Cached per seed so heads share the work.
        by_seed = {}
        for seed in seeds:
            seed_rows = subsample_within_family(train_rows, args.train_fraction, seed)
            if not seed_rows:
                raise ValueError("Fold %d seed %d has no training rows at fraction %r"
                                 % (fold_index, seed, args.train_fraction))
            by_seed[seed] = (seed_rows,) + fit_channel_standardizer(
                states, lengths, seed_rows, args.max_length)
            if args.train_fraction < 1.0:
                subsamples.append({"fold": fold_index, "seed": seed,
                                   "fraction": args.train_fraction,
                                   **subsample_digest(seed_rows)})

        for name in heads:
            for seed in seeds:
                train_rows_seed, mean, scale = by_seed[seed]
                head, history, best = fit(states, lengths, train_rows_seed, val_rows, name,
                                          args, seed, mean, scale, torch, device, cache)
                q_test = contrast_scores(head, states, lengths, test_rows, mean, scale,
                                         args.max_length, name, torch, device, cache=cache)
                for row, value in zip(test_rows, q_test):
                    predictions.append({
                        "contrast_id": row["contrast_id"], "domain": row["domain"],
                        "family": row["family"], "head": name, "fold": fold_index,
                        "seed": seed, "d": row["d"], "q_learned": value,
                        "q_frozen": row.get("q_frozen"),
                        "restores_wild_type": row["restores_wild_type"]})
                accuracy, families = family_macro_accuracy(test_rows, q_test)
                records.append({"head": name, "fold": fold_index, "seed": seed,
                                "parameters": sum(p.numel() for p in head.parameters()),
                                "train": len(train_rows_seed), "test": len(test_rows),
                                "train_fraction": args.train_fraction,
                                "test_families": families,
                                # Recorded so the matched-update-budget claim is checkable
                                # from the artifacts rather than re-derived by hand.
                                "steps_per_epoch": best["steps"],
                                "selected_epoch": best["epoch"],
                                "objective": args.objective,
                                # Patience is counted in optimizer updates by the spec; the
                                # loop counts validations, which are max_steps apart.
                                "patience_updates": args.patience * args.max_steps,
                                "val_family_macro_accuracy": best["accuracy"],
                                "val_mae": best["mae"],
                                "test_family_macro_accuracy": accuracy,
                                "test_mae": pair_mae(test_rows, q_test),
                                "test_zero_predictor_mae": zero_predictor_mae(test_rows),
                                "epochs_run": len(history)})
                print(json.dumps(records[-1]), flush=True)

    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    summary = summarize(predictions, heads, args)
    summary["runs"] = records
    summary["subsamples"] = subsamples
    summary["device"] = device
    summary["config"] = {k: (str(v) if isinstance(v, Path) else v)
                         for k, v in vars(args).items()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("runs", "config")}, indent=2), flush=True)


def pooled(predictions, head_name):
    """Average seeds per contrast for one head; returns aligned rows, learned q, frozen q."""
    merged = defaultdict(list)
    for row in predictions:
        if row["head"] == head_name:
            merged[row["contrast_id"]].append(row)
    rows, learned, frozen = [], [], []
    for group in merged.values():
        rows.append(group[0])
        learned.append(statistics.fmean(r["q_learned"] for r in group))
        frozen.append(group[0]["q_frozen"])
    return rows, learned, frozen




def summarize(predictions, heads, args):
    out = {"heads": {}, "contrasts": None, "comparisons": []}
    cache = {}
    for name in heads:
        rows, learned, frozen = pooled(predictions, name)
        cache[name] = (rows, learned, frozen)
        out["heads"][name] = endpoint_block(rows, learned)
        out["contrasts"] = len(rows)
        out["domains"] = len(set(r["domain"] for r in rows))
        out["families"] = len(set(r["family"] for r in rows))
    first = heads[0]
    rows, _, frozen = cache[first]
    if all(v is not None for v in frozen):
        out["frozen"] = endpoint_block(rows, frozen)
        for name in heads:
            r, learned, f = cache[name]
            out["comparisons"].append(
                compare("%s vs frozen" % name, r, learned, r, f,
                        args.bootstrap, args.bootstrap_seed))
    pairs = [("local_mean", "whole_chain_mean"), ("local_attention", "local_mean")]
    for a, b in pairs:
        if a in cache and b in cache:
            ra, qa, _ = cache[a]
            rb, qb, _ = cache[b]
            order = {r["contrast_id"]: i for i, r in enumerate(rb)}
            if set(order) == set(r["contrast_id"] for r in ra):
                aligned_b = [qb[order[r["contrast_id"]]] for r in ra]
                out["comparisons"].append(
                    compare("%s vs %s" % (a, b), ra, qa, ra, aligned_b,
                            args.bootstrap, args.bootstrap_seed))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--states", required=True, type=Path)
    parser.add_argument("--lengths", required=True, type=Path)
    parser.add_argument("--contrasts", required=True, type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--heads", default=",".join(th.HEADS))
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--fold-seed", type=int, default=7)
    parser.add_argument("--seeds", default="7,17,27")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=72)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="fraction of each family's training contrasts to keep")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--objective", choices=("ranking", "regression"), default="ranking",
                        help="ranking fits a signed preference with a hinge loss; "
                             "regression fits the energy change in kcal/mol with MSE")
    parser.add_argument("--channels", default="",
                        help="column-slice the feature tensor: a named set (%s) or an "
                             "explicit list like 0-148,170-172"
                             % ",".join(sorted(CHANNEL_SETS)))
    parser.add_argument("--resident", choices=("auto", "on", "off"), default="auto",
                        help="hold the feature tensor and pooling masks on the device; "
                             "auto means on for cuda, off for cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
