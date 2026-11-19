#!/bin/bash
# Binary (Healthy vs Not Healthy) reruns with class balancing (--balance)
set -u
cd /esat/biomeddata/users/ntzavara/DIOPTRA
PY=/esat/biomeddata/users/ntzavara/miniconda3/envs/dioptra/bin/python
T=$(( $(nproc) - 4 )); [ $T -gt 8 ] && T=8; [ $T -lt 1 ] && T=1
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MPLBACKEND=Agg PYTHONUNBUFFERED=1
LOG=logs_final; mkdir -p $LOG
echo "[$(date)] host=$(hostname) threads=$T"
run() { name=$1; shift; echo "[$(date)] START $name"
  $PY TabPFN.py --variables protein "$@" --balance --save_fig < /dev/null > $LOG/$name.log 2>&1
  echo "[$(date)] END $name rc=$?"; }
run conc_binary_balanced --data_path Data/processed/data_protein_concentrations.csv --classes 2 --output_path TabPFN/final_concentrations_balanced
run netmfi_binary_balanced --data_path Data/processed/data_protein_netmfi.csv --classes 2 --output_path TabPFN/final_netmfi_balanced
echo "[$(date)] ALL DONE"
