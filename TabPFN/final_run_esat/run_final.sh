#!/bin/bash
# Final protein benchmarks (HANDOVER.md): 4 TabPFN.py runs in order, then comparison table.
# Usage (on a GPU host): bash run_final.sh
set -u
cd /esat/biomeddata/users/ntzavara/DIOPTRA
export QT_XCB_GL_INTEGRATION=${QT_XCB_GL_INTEGRATION:-xcb}
PY=/esat/biomeddata/users/ntzavara/miniconda3/envs/dioptra/bin/python
# leave >=4 cores free: cap threads at (nproc - 4), max 8
T=$(( $(nproc) - 4 )); [ $T -gt 8 ] && T=8; [ $T -lt 1 ] && T=1
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
LOG=logs_final; mkdir -p $LOG
echo "[$(date)] host=$(hostname) threads=$T"
run() { name=$1; shift; echo "[$(date)] START $name"
  $PY TabPFN.py --variables protein "$@" --save_fig < /dev/null > $LOG/$name.log 2>&1
  echo "[$(date)] END $name rc=$?"; }
run conc_4class --data_path Data/processed/data_protein_concentrations.csv --classes 4 --output_path TabPFN/final_concentrations
run conc_binary --data_path Data/processed/data_protein_concentrations.csv --classes 2 --output_path TabPFN/final_concentrations
run netmfi_4class --data_path Data/processed/data_protein_netmfi.csv --classes 4 --output_path TabPFN/final_netmfi
run netmfi_binary --data_path Data/processed/data_protein_netmfi.csv --classes 2 --output_path TabPFN/final_netmfi
$PY TabPFN/compare_results.py > $LOG/compare.log 2>&1; echo "[$(date)] compare rc=$?"
echo "[$(date)] ALL DONE"
