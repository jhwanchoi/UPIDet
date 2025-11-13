#!/usr/bin/env bash

set -x
NGPUS=$1
PY_ARGS=${@:2}

# Use PYTHON_CMD if set, otherwise fall back to 'python'
PYTHON_CMD=${PYTHON_CMD:-python}

${PYTHON_CMD} -m torch.distributed.launch --nproc_per_node=${NGPUS} test.py --launcher pytorch ${PY_ARGS}
