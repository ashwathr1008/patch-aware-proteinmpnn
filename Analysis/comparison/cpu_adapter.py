"""CPU-only native ThermoMPNN(-D) loading and parent-anchored pair predictions.

Imports released model classes without importing the CUDA CLI or Lightning trainer.
No upstream source is patched and no model forward/mask is reimplemented.
"""
import ast
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

import bootstrap
bootstrap.configure()
import numpy as np
from omegaconf import OmegaConf
import torch

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
CANONICAL = set(ALPHABET[:-1])
REVISION = "df9a75aaddb674a7c4c193005031fc0536d325fb"
AA3 = dict(zip("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(), ALPHABET[:-1]))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def mutation_list(parent, sequence):
    if not parent or len(parent) != len(sequence) or set(parent + sequence) - CANONICAL:
        raise ValueError("Expected complete aligned canonical sequences, no indels")
    changes = [(i, a, b) for i, (a, b) in enumerate(zip(parent, sequence)) if a != b]
    if len(changes) > 2:
        raise ValueError("More than two mutations relative to the original parent is unsupported")
    return changes


def read_backbone(path, parent):
    """Require exact full-chain identity and complete unambiguous backbone coordinates."""
    if file_hash(path) != parent["pdb_sha256"]:
        raise ValueError("Reference backbone checksum mismatch")
    residues = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or line[21:22] != parent["chain"]:
            continue
        atom = line[12:16].strip()
        if atom not in ("N", "CA", "C", "O"):
            continue
        if line[16:17] not in (" ", "") or line[17:20] not in AA3:
            raise ValueError("Unsupported alternative conformer or residue")
        key = (int(line[22:26]), line[26:27].strip())
        residue = residues.setdefault(key, {"aa": AA3[line[17:20]], "atoms": {}})
        if residue["aa"] != AA3[line[17:20]] or atom in residue["atoms"]:
            raise ValueError("Ambiguous backbone residue/atom")
        residue["atoms"][atom] = [float(line[start:start + 8]) for start in (30, 38, 46)]
    keys = sorted(residues)
    if "".join(residues[k]["aa"] for k in keys) != parent["reference_sequence"]:
        raise ValueError("Original parent sequence does not exactly match the PDB chain")
    if any(k[1] for k in keys) or any(b[0] != a[0] + 1 for a, b in zip(keys, keys[1:])):
        raise ValueError("Numbering gaps/insertion codes require an explicit unsupported remapping")
    try:
        coordinates = [[residues[k]["atoms"][a] for a in ("N", "CA", "C", "O")] for k in keys]
    except KeyError as error:
        raise ValueError("Incomplete N/CA/C/O backbone") from error
    X = torch.tensor([coordinates], dtype=torch.float32, device="cpu")
    if not torch.isfinite(X).all():
        raise ValueError("Nonfinite backbone")
    length = len(keys)
    mask = torch.ones(1, length)
    S = torch.tensor([[ALPHABET.index(a) for a in parent["reference_sequence"]]], dtype=torch.long)
    # Native tied_featurize_mut uses these indices for one complete chain.
    return {"X": X, "S": S, "mask": mask, "chain_M": mask.clone(),
            "residue_idx": torch.arange(length)[None], "chain_encoding_all": mask.long()}


def native_config(repo, mode):
    """Apply the exact upstream parse_cfg function without trainer/import side effects."""
    cfg = OmegaConf.load(repo / "examples/configs" / ("epistatic.yaml" if mode == "epistatic" else "single.yaml"))
    source = repo / "thermompnn/train_thermompnn.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_cfg")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    cfg = namespace["parse_cfg"](cfg)
    cfg.platform = {"accel": "cpu", "thermompnn_dir": str(repo)}
    return cfg


class CPUModel:
    def __init__(self, repo=None, mode="epistatic", member=1):
        if mode not in ("epistatic", "additive") or member not in (1, 2, 3):
            raise ValueError("Unsupported mode/member")
        self.repo = Path(repo or bootstrap.PROJECT / "ThermoMPNN-D").resolve()
        revision = subprocess.check_output(["git", "-c", f"safe.directory={self.repo.as_posix()}", "-C", str(self.repo), "rev-parse", "HEAD"], text=True).strip()
        if revision != REVISION:
            raise ValueError("Unverified upstream revision; expected " + REVISION)
        sys.path.insert(0, str(self.repo))
        native = importlib.import_module("thermompnn.model.v2_model")
        if not Path(native.__file__).resolve().is_relative_to(self.repo):
            raise ValueError("A different ThermoMPNN installation was imported")
        cfg = native_config(self.repo, mode)
        klass = native.TransferModelv2Siamese if mode == "epistatic" else native.TransferModelv2
        self.model = klass(cfg).to("cpu")
        self.checkpoint = self.repo / "model_weights" / (("ThermoMPNN-D" if mode == "epistatic" else "ThermoMPNN") + f"-ens{member}.ckpt")
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = {k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items() if k.startswith("model.")}
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False)
        self.model.eval()
        self.mode, self.member = mode, member
        self.cfg = cfg
        self.before = model_hash(self.model)
        self.endpoint_cache = {}
        self.metadata = {"mode": mode, "member": member, "source_revision": revision,
                         "checkpoint_sha256": file_hash(self.checkpoint), "checkpoint": str(self.checkpoint),
                         "base_checkpoint_sha256": file_hash(self.repo / "vanilla_model_weights/v_48_020.pt"),
                         "native_decoder": "upstream all-visible context unchanged", "device": "cpu",
                         "single_endpoint_policy": "native Siamese single zero-embedding path" if mode == "epistatic" else "native single-mutant model",
                         "torch_version": str(torch.__version__)}

    @torch.no_grad()
    def _forward(self, features, changes_batch):
        if not changes_batch or any(not c or len(c) != len(changes_batch[0]) for c in changes_batch):
            raise ValueError("Batch members must have the same nonzero mutation count")
        count = len(changes_batch)
        pos = torch.tensor([[c[0] for c in changes] for changes in changes_batch])
        wild = torch.tensor([[ALPHABET.index(c[1]) for c in changes] for changes in changes_batch])
        mutant = torch.tensor([[ALPHABET.index(c[2]) for c in changes] for changes in changes_batch])
        expand = lambda t: t.expand(count, *([-1] * (t.ndim - 1))).contiguous().clone()
        # The upstream forward signature requires a ddG slot, but never reads it.
        # Supply zeros, not experimental targets, for every prediction.
        tensors = [expand(features[key]) for key in ("X", "S", "mask", "chain_M", "residue_idx", "chain_encoding_all")]
        outputs = self.model(*tensors, pos, wild, mutant, torch.zeros(count, 1), None)
        values = (outputs[0] + outputs[1]) / 2 if self.mode == "epistatic" else outputs[0]
        if not torch.isfinite(values).all():
            raise ValueError("Native model returned nonfinite predictions")
        return values.reshape(-1).cpu().tolist()

    @torch.no_grad()
    def endpoints(self, features, parent_sequence, sequences, batch_size=16):
        """Native DDG(parent -> sequence); additive mode sums single-mutant effects."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        expected = torch.tensor([[ALPHABET.index(a) for a in parent_sequence]], dtype=torch.long)
        if not torch.equal(features["S"], expected) or features["X"].shape[1] != len(parent_sequence):
            raise ValueError("Features do not describe the declared original parent")
        mutations = {s: mutation_list(parent_sequence, s) for s in dict.fromkeys(sequences)}
        needed = {}
        for changes in mutations.values():
            if changes:
                if self.mode == "additive":
                    for change in changes:
                        needed[(change,)] = None
                else:
                    needed[tuple(changes)] = None
        prefix = hashlib.sha256(parent_sequence.encode() + b"".join(
            features[k].contiguous().numpy().tobytes() for k in sorted(features))).hexdigest()
        for size in (1, 2):
            missing = [c for c in needed if len(c) == size and (prefix, c) not in self.endpoint_cache]
            for start in range(0, len(missing), batch_size):
                chunk = missing[start:start + batch_size]
                for changes, value in zip(chunk, self._forward(features, chunk)):
                    self.endpoint_cache[(prefix, changes)] = value
        values = {}
        for sequence, changes in mutations.items():
            if not changes:
                values[sequence] = 0.0
            elif self.mode == "additive":
                values[sequence] = sum(self.endpoint_cache[(prefix, (c,))] for c in changes)
            else:
                values[sequence] = self.endpoint_cache[(prefix, tuple(changes))]
        return values

    def predict_pairs(self, parent, pdb_path, rows, batch_size=16):
        features = read_backbone(pdb_path, parent)
        sequences = [row[key] for row in rows for key in ("reference_sequence", "variant_sequence")]
        for row in rows:
            if row["reference_sequence"] == row["variant_sequence"] or Counter(row["reference_sequence"]) != Counter(row["variant_sequence"]):
                raise ValueError("Expected composition-preserving nonidentity swaps")
        values = self.endpoints(features, parent["reference_sequence"], sequences, batch_size)
        return [{"pair_id": row["pair_id"], "reference_anchor_ddg": values[row["reference_sequence"]],
                 "variant_anchor_ddg": values[row["variant_sequence"]],
                 "prediction_ddg_kcal_mol": values[row["variant_sequence"]] - values[row["reference_sequence"]]} for row in rows]

    def verify_unchanged(self):
        if self.model.training or any(p.device.type != "cpu" or p.requires_grad or p.grad is not None for p in self.model.parameters()) or model_hash(self.model) != self.before:
            raise RuntimeError("Frozen evaluation-only model verification failed")
        if any(getattr(module, "augment_eps", 0) != 0 for module in self.model.modules()):
            raise RuntimeError("Coordinate noise must remain disabled")
        return True
