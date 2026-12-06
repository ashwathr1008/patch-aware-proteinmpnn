# Superseded 10k stability-head runs

These November CPU runs used 7,000 training pairs each. The saved validation histories support the [early-stopping audit](../../../Analysis/training_diagnostics/README.md), and the common-test predictions support the [historical comparator export](../../../Analysis/comparison/prepare_inputs.py).

We joined the parent IDs represented in each run's dataset to the HSSP family assignments in the [corrected split audit](../../../Analysis/family_retraining/split_audit.json). In each legacy run, two known families (1A0N and 5UOI) occurred in both training and test, three in training and validation, and three in validation and test. These counts refer to family overlap. They do not imply identical measured pairs across partitions.

Use the [149-feature study](../../../Analysis/local_heads/README.md) for the report's screened, family-held-out results. The archived files retain their original bytes. Historical provenance entries with paths beginning with `Results/stability-head-` refer to the corresponding directory here. Local reruns still write to their configured output directories. The benchmark timing summary is preserved in [cpu_benchmark_10000.json](../../../Analysis/scorer_training_data/cpu_benchmark_10000.json).

[The migration manifest](migration_manifest.json) records each original and archived path with its byte count and SHA-256, plus the removed benchmark-cache and process-bookkeeping identities. These records remain recoverable from Git history. The earlier archive manifests retain their original scope and date.
