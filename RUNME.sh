#!/usr/bin/env bash
# Regenerates every figure in figures/. Deterministic, CPU only.
set -e
mkdir -p figures
python3 run_experiments.py