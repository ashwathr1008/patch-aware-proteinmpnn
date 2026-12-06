#!/bin/bash
set -euo pipefail
cd /home/kirti/af2_swap_run
export PATH=/home/kirti/af2_swap_run/software/cf155-env/bin:$PATH
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
echo "### MSA start $(date -Is)"
echo "### service: ColabFold public MMseqs2 API (api.colabfold.com), retrieved $(date -Is)"
colabfold_batch --msa-only outputs/cohort/parents.fasta outputs/parent_msas
echo "### MSA done $(date -Is)"
ls outputs/parent_msas/*.a3m | wc -l
