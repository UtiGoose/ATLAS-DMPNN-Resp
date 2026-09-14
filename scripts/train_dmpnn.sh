#!/usr/bin/env bash
set -euo pipefail
DATA="${1:-data/bbbp.csv}"
TARGET="${2:-p_np}"
SEED="${3:-0}"
EPOCHS="${4:-30}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
NAME="$(basename "${DATA%.*}")"
RUN="runs/${NAME}_dmpnn_seed${SEED}"
mkdir -p runs
python -m chemprop.cli.main train \
  -i "$DATA" -s smiles --target-columns "$TARGET" -o "$RUN" \
  -t classification --metrics roc prc --splits-column split \
  --data-seed "$SEED" --pytorch-seed "$SEED" \
  --epochs "$EPOCHS" --patience 15 -b 64 --dropout 0.0 \
  --message-hidden-dim 300 --depth 3 --ffn-hidden-dim 300 --ffn-num-layers 2 \
  --batch-norm --multi-hot-atom-featurizer-mode ORGANIC \
  --max-lr 5e-4 --final-lr 1e-5 --weight-decay 1e-5 --lr-schedule cosine
python -c "
import pandas as pd
d = pd.read_csv('$DATA')
d[d.split == 'test'].to_csv('$RUN/test.csv', index=False)
"
python -m chemprop.cli.main predict -i "$RUN/test.csv" -s smiles \
  --model-path "$RUN/model_0/best.pt" -o "$RUN/preds.csv" \
  --multi-hot-atom-featurizer-mode ORGANIC
python scripts/score.py "$RUN/test.csv" "$RUN/preds.csv" "$TARGET"
