# AF2 swap run — environment provenance

Repo: https://github.com/ashwathr1008/patch-aware-proteinmpnn
Pinned commit: 2100185236152f2d85ab1cf210ac93d2b9fc5f44
Host: MAIL-10 (mail10), 3x NVIDIA RTX 6000 Ada, driver 580.196.07
Run root: /home/kirti/af2_swap_run

## Why localcolabfold's installer was NOT used
`localcolabfold` tag v1.5.5 installs ColabFold from `git+.../ColabFold` with no
version ref (unpinned main) and requests `jax[cuda11_pip]`, which is wrong for
sm_89 and unmaintained. That would not have been reproducible. Installed with
explicit pins instead.

## Resolved stack (working)
colabfold==1.5.5
alphafold-colabfold==2.3.6
jax==0.4.23
jaxlib==0.4.23+cuda12.cudnn89
dm-haiku==0.0.10
chex==0.1.85
numpy==1.26.4
tensorflow-cpu==2.15.1

## Constraint chain that forces these versions
- colabfold 1.5.5 hard-pins dm-haiku==0.0.10
- dm-haiku 0.0.10 uses jax.linear_util, REMOVED in jax 0.4.24
  -> jax must be <= 0.4.23
- chex >= 0.1.86 requires jax >= 0.4.27 -> chex pinned to 0.1.85
- jax 0.4.23 requires numpy < 2; tensorflow-cpu 2.22 is built against numpy 2
  -> tensorflow-cpu pinned to 2.15.1
- jaxlib 0.4.23+cuda12 is monolithic; the jax-cuda12-plugin / jax-cuda12-pjrt
  packages (0.4.28) must be UNINSTALLED or the CUDA backend fails with
  "Mismatched PJRT plugin API version (0.51) vs framework (0.40)"

## Weights
Only params_model_1_ptm.npz is used (spec: model_1_ptm only).
multimer_v3 and non-pTM params were downloaded by colabfold.download and then
deleted to reclaim ~3.7 GB (host root filesystem was at 98%).
Kept: params_model_{1..5}_ptm.npz in software/weights/params/

## Alignment source
ColabFold public MMseqs2 API (api.colabfold.com), user-authorized.
Retrieval date recorded in logs/msa.log.

## Production settings (spec section 2)
--model-type alphafold2_ptm --model-order 1 --num-models 1
--num-recycle 3 --recycle-early-stop-tolerance 0
--random-seed 0 --num-seeds 3  (seeds 0,1,2)
templates off (default), dropout off (default), unrelaxed output (no --amber)
