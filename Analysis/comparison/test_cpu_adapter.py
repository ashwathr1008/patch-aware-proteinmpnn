"""Real-checkpoint CPU invariants, anchoring and native inference equivalence."""
import ast
import csv
import json
import unittest
from unittest.mock import patch

import bootstrap
from cpu_adapter import CPUModel, ALPHABET, mutation_list, read_backbone
import torch
import numpy as np


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(137)
        with (bootstrap.HERE / "inputs/common_swap_test.csv").open() as stream:
            cls.row = next(csv.DictReader(stream))
        parents = json.loads((bootstrap.HERE / "inputs/parents.json").read_text())
        cls.parent = next(p for p in parents if p["parent_id"] == cls.row["parent_id"])
        cls.path = bootstrap.HERE / cls.parent["pdb_path"]
        cls.features = read_backbone(cls.path, cls.parent)
        cls.epistatic = CPUModel(mode="epistatic")
        cls.additive = CPUModel(mode="additive")

    def test_zero_single_double_alignment_and_frozen_cpu(self):
        sequence = self.parent["reference_sequence"]
        self.assertEqual(mutation_list(sequence, sequence), [])
        with self.assertRaises(ValueError):
            mutation_list(sequence, sequence + "A")
        wrong = dict(self.parent, reference_sequence="A" + sequence[1:])
        with self.assertRaises(ValueError):
            read_backbone(self.path, wrong)
        single = ("A" if sequence[0] != "A" else "C") + sequence[1:]
        for model in (self.epistatic, self.additive):
            values = model.endpoints(self.features, sequence, [sequence, single, self.row["variant_sequence"]])
            self.assertEqual(values[sequence], 0)
            self.assertTrue(all(np.isfinite(v) for v in values.values()))
            self.assertTrue(all(p.device.type == "cpu" for p in model.model.parameters()))
            self.assertTrue(model.verify_unchanged())

    def test_native_forwards_do_not_read_label_placeholder(self):
        tree = ast.parse((self.epistatic.repo / "thermompnn/model/v2_model.py").read_text())
        for name in ("TransferModelv2", "TransferModelv2Siamese"):
            klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
            forward = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
            reads = [n for n in ast.walk(forward) if isinstance(n, ast.Name) and n.id == "mut_ddGs" and isinstance(n.ctx, ast.Load)]
            self.assertEqual(reads, [], "Native forward unexpectedly reads its label slot")

    def test_pair_subtraction_antisymmetry_labels_ignored_and_batch_invariance(self):
        reversed_row = dict(self.row, reference_sequence=self.row["variant_sequence"], variant_sequence=self.row["reference_sequence"])
        for model in (self.epistatic, self.additive):
            model.endpoint_cache.clear()
            original = model.predict_pairs(self.parent, self.path, [self.row], batch_size=1)[0]
            model.endpoint_cache.clear()
            reverse = model.predict_pairs(self.parent, self.path, [reversed_row], batch_size=8)[0]
            self.assertAlmostEqual(original["prediction_ddg_kcal_mol"], -reverse["prediction_ddg_kcal_mol"], places=5)
            changed_label = dict(self.row, experimental_ddg_kcal_mol="99999")
            same_cache_baseline = model.predict_pairs(self.parent, self.path, [self.row])[0]
            self.assertEqual(same_cache_baseline, model.predict_pairs(self.parent, self.path, [changed_label])[0])
            self.assertAlmostEqual(original["prediction_ddg_kcal_mol"], original["variant_anchor_ddg"] - original["reference_anchor_ddg"])

    def test_epistatic_matches_official_fast_helper_on_cpu(self):
        # Run the author's exact fast helper with its one device literal changed in memory.
        # The checkout is never rewritten. This is an independent native inference path.
        repo = self.epistatic.repo
        tree = ast.parse((repo / "v2_ssm.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_double")
        class CPUDevice(ast.NodeTransformer):
            def visit_Constant(self, node):
                return ast.copy_location(ast.Constant("cpu"), node) if node.value == "cuda" else node
        function = CPUDevice().visit(function)
        native = __import__("thermompnn.model.v2_model", fromlist=["_dist", "batched_index_select"])
        namespace = {"torch": torch, "np": np, "tqdm": lambda value: value,
                     "_dist": native._dist, "batched_index_select": native.batched_index_select}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "native_run_double_cpu", "exec"), namespace)
        sequences = [self.row["reference_sequence"], self.row["variant_sequence"]]
        changes = [mutation_list(self.parent["reference_sequence"], s) for s in sequences]
        self.assertTrue(all(len(c) == 2 for c in changes))
        pos = torch.tensor([[c[0] for c in item] for item in changes])
        wild = torch.tensor([[ALPHABET.index(c[1]) for c in item] for item in changes])
        mutant = torch.tensor([[ALPHABET.index(c[2]) for c in item] for item in changes])
        with torch.no_grad():
            features = self.features
            hidden, embed, _, edges = self.epistatic.model.prot_mpnn(*[features[k] for k in ("X", "S", "mask", "chain_M", "residue_idx", "chain_encoding_all")])
            official = namespace["run_double"](hidden, embed, self.epistatic.cfg, [(pos, wild, mutant)], 2,
                                                self.epistatic.model, features["X"], features["mask"], edges)
        self.epistatic.endpoint_cache.clear()
        direct = self.epistatic.endpoints(features, self.parent["reference_sequence"], sequences, batch_size=2)
        np.testing.assert_allclose(official, [direct[s] for s in sequences], atol=1e-5, rtol=1e-5)
        self.epistatic.verify_unchanged()

    def test_additive_matches_official_single_table(self):
        model, cfg, features = self.additive.model, self.additive.cfg, self.features
        with torch.no_grad():
            hidden, embed, _, _ = model.prot_mpnn(*[features[k] for k in ("X", "S", "mask", "chain_M", "residue_idx", "chain_encoding_all")])
            vector = torch.cat([torch.cat(hidden[:cfg.model.num_final_layers], -1), embed], -1).squeeze(0)
            table = model.ddg_out(model.light_attention(vector.unsqueeze(-1)))
            table -= torch.gather(table, 1, features["S"].squeeze(0)[:, None])
            sequence = self.row["variant_sequence"]
            expected = sum(table[i, ALPHABET.index(b)].item() for i, a, b in mutation_list(self.parent["reference_sequence"], sequence))
        self.additive.endpoint_cache.clear()
        actual = self.additive.endpoints(features, self.parent["reference_sequence"], [sequence])[sequence]
        self.assertAlmostEqual(expected, actual, places=5)


if __name__ == "__main__":
    unittest.main()
