#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

exec python -m streamlit run app.py "$@"