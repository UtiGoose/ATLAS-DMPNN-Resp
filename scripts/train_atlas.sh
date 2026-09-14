#!/usr/bin/env bash
set -euo pipefail
DATA="${1:-data/bbbp.csv}"
TARGET="${2:-p_np}"
SEED="${3:-0}"
EPOCHS="${4:-30}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
NAME="$(basename "${DATA%.*}")"
RUN="runs/${NAME}_atlas_seed${SEED}"
MOTIFS="motifs/${NAME}_seed${SEED}.json"

mkdir -p motifs runs
if [ ! -f "$MOTIFS" ]; then
  python -c "
import pandas as pd
d = pd.read_csv('$DATA')
d[d.split == 'train'][['smiles', '$TARGET']].to_csv('$RUN.train.csv', index=False)
"
  python -m chemprop.motif.aco_miner -i "$RUN.train.csv" -s smiles -o "$MOTIFS" \
    -y "$TARGET" --n-ants 200 --n-iter 100 --top-k 30 --seed "$SEED"
  rm -f "$RUN.train.csv"
fi

python -m chemprop.cli.main train \
  -i "$DATA" -s smiles --target-columns "$TARGET" -o "$RUN" \
  -t classification --metrics roc prc --splits-column split \
  --data-seed "$SEED" --pytorch-seed "$SEED" \
  --epochs "$EPOCHS" --patience 15 -b 64 --dropout 0.0 \
  --message-hidden-dim 300 --depth 3 --ffn-hidden-dim 300 --ffn-num-layers 2 \
  --batch-norm --multi-hot-atom-featurizer-mode ORGANIC \
  --max-lr 5e-4 --final-lr 1e-5 --weight-decay 1e-5 --lr-schedule cosine \
  --use-attention --use-position-encoding --use-ring-encoding \
  --use-motif-encoding --motif-library-path "$MOTIFS" \
  --use-mol-descriptors --tracking-metric roc

python -c "
import pandas as pd
d = pd.read_csv('$DATA')
d[d.split == 'test'].to_csv('$RUN/test.csv', index=False)
"
python -m chemprop.cli.main predict -i "$RUN/test.csv" -s smiles \
  --model-path "$RUN/model_0/best.pt" -o "$RUN/preds.csv" \
  --multi-hot-atom-featurizer-mode ORGANIC
python scripts/score.py "$RUN/test.csv" "$RUN/preds.csv" "$TARGET"
