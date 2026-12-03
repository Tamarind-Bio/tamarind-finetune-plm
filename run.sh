#!/bin/bash
# Training and prediction share this entrypoint: the SDK reads TAMARIND_MODE=predict and serves the model instead.
set -euo pipefail
cd /app
python train.py
