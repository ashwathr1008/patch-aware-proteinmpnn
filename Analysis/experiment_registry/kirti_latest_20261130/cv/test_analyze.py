"""Prediction-integrity and matched-comparison tests; synthetic gzip inputs."""
import csv
import gzip
import io
from pathlib import Path
import tempfile
import unittest

import analyze


class CVTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"predictions.csv.gz"

    def rows(self):
        return [dict(contrast_id=str(cid),domain="D"+str(cid),family="F"+str(cid),fold=cid,
            head=head,seed=seed,d=1 if cid==0 else -1,q_learned=.2 if cid==0 else -.3,
            q_frozen=.1 if cid==0 else -.1,restores_wild_type="False")
            for head in analyze.HEADS[:2] for seed in analyze.SEEDS for cid in range(2)]

    def write(self,rows):
        stream=io.StringIO(newline="");writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
        with gzip.open(self.path,"wt",encoding="utf-8",newline="") as handle:handle.write(stream.getvalue())

    def test_complete_two_head_campaign_aligns_with_common_truth(self):
        self.write(self.rows())
        truth,scores,counts=analyze.load_arm(self.path,analyze.HEADS[:2],enforce_counts=False)
        again,_,_=analyze.load_arm(self.path,analyze.HEADS[:2],truth,enforce_counts=False)
        self.assertIs(again,truth)
        self.assertEqual(counts["rows"],12)
        self.assertEqual(len(scores),6)

    def test_duplicate_or_missing_fit_predictions_rejected(self):
        for rows in (self.rows()+[self.rows()[0]],self.rows()[:-1]):
            self.write(rows)
            with self.assertRaisesRegex(ValueError,"duplicate|coverage"):
                analyze.load_arm(self.path,analyze.HEADS[:2],enforce_counts=False)

    def test_changed_label_or_frozen_score_between_arms_rejected(self):
        self.write(self.rows());truth,_,_=analyze.load_arm(self.path,analyze.HEADS[:2],enforce_counts=False)
        for key in ("d","q_frozen"):
            rows=self.rows();rows[0][key]=.123
            self.write(rows)
            with self.assertRaisesRegex(ValueError,"identity differs"):
                analyze.load_arm(self.path,analyze.HEADS[:2],truth,enforce_counts=False)

    def test_nonfinite_scores_and_zero_targets_rejected(self):
        for key,value in (("q_learned","nan"),("d",0)):
            rows=self.rows();rows[0][key]=value;self.write(rows)
            with self.assertRaises(ValueError):
                analyze.load_arm(self.path,analyze.HEADS[:2],enforce_counts=False)

    def test_selected_comparisons_are_complete_unique_and_oriented(self):
        models={"frozen":{}}
        for arm in analyze.ARMS:
            for head in analyze.HEADS if arm in ("a149","b173","c152","s3","s24") else analyze.HEADS[:2]:
                models[arm+"/"+head]={}
        comparisons=analyze.contrasts_for(models)
        self.assertEqual(len(comparisons),67)
        self.assertEqual(sum(r["question"]=="learned_vs_frozen" for r in comparisons),25)
        self.assertEqual(sum(r["question"]=="output_feature_representation" for r in comparisons),9)
        self.assertIn(dict(question="output_feature_representation",left="b173/whole_chain_mean",right="a149/whole_chain_mean"),comparisons)
        self.assertIn(dict(question="step_budget",left="d25/local_mean",right="d25-stepcoupled/local_mean"),comparisons)

    def test_component_draws_keep_linked_families_together(self):
        mapping={"a":"linked","b":"linked","c":"single"}
        draws=analyze.metric.draws_for(mapping,100,137)
        self.assertTrue(all(draw.count("a")==draw.count("b") for draw in draws))
        self.assertTrue(any(len(draw)!=3 for draw in draws))

    def test_ensemble_score_is_not_mean_seed_metric(self):
        # Two correct weak scores and one incorrect large score: mean seed
        # accuracy is2/3, but accuracy of the mean score is0.
        values=[.1,.1,-1.]
        mean_metric=sum(analyze.metric.correctness(v,1.) for v in values)/3
        ensemble_metric=analyze.metric.correctness(sum(values)/3,1.)
        self.assertAlmostEqual(mean_metric,2/3)
        self.assertEqual(ensemble_metric,0.)


if __name__=="__main__":unittest.main()
