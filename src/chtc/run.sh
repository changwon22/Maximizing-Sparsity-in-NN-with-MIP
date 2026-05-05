#!/bin/bash

set -e

mkdir -p result

python3 run.py \
  --Model "$1" \
  --N "$2" \
  --d "$3" \
  --dgm "$4" \
  --seed "$5" \
  --hours "$6"
