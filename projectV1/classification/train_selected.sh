#!/usr/bin/env bash
# Kräftiges Training für data_selected
#   = 20 Klassen, ALLE Bilder (Fotos + Renders) aus final_dataset/selected_parts
#     + 3023/54200 aus Legosteine_comp
#
# Datensatz (einmalig) bauen:
#   cd <repo-root>
#   .venv/bin/python projectV1/classification/build_dataset.py \
#       --source final_dataset/selected_parts/photos \
#       --source final_dataset/selected_parts/renders \
#       --repeats 1 --link --out projectV1/classification/data_selected --force
#   .venv/bin/python projectV1/classification/add_classes_linked.py \
#       --data projectV1/classification/data_selected \
#       --source Legosteine_comp --classes 3023 54200
#
# Datensatz auf das schnelle Linux-Dateisystem spiegeln (stabil + schneller):
#   bash projectV1/classification/sync_fast_dataset.sh
#
# Dann:
#   bash projectV1/classification/train_selected.sh
#
# Alles per Umgebungsvariable überschreibbar, z.B.:
#   MODEL=yolo26s-cls.pt EPOCHS=100 bash projectV1/classification/train_selected.sh
#
# HINWEIS: Die Run-Benennung nutzt absichtlich RUN_NAME statt NAME, weil NAME
# auf manchen Systemen (z.B. WSL) bereits mit dem Rechnernamen belegt ist und
# sonst den --name-Parameter überschreiben würde.
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${MODEL:-yolo26m-cls.pt}"    # größtes verfügbares Basis-Modell ("viele Parameter")
ARCH="${ARCH:-yolo26m-cls}"         # nur für den publizierten Dateinamen
EPOCHS="${EPOCHS:-300}"             # viele Epochen; Early Stopping begrenzt
PATIENCE="${PATIENCE:-50}"
BATCH="${BATCH:-48}"                # bei CUDA-Out-of-Memory auf 32/24 senken
DEVICE="${DEVICE:-0}"               # 0 = RTX 3060 Ti
RUN_NAME="${RUN_NAME:-cls_legosteine_20_selected}"
DATASET="${DATASET:-legosteine-20-selected}"
LR0="${LR0:-1e-3}"

# Bevorzugt die lokale Kopie (ext4) - stabiler als /mnt/c und schneller.
DATA="${DATA:-$HOME/datasets/legosteine-20-selected}"
if [ ! -d "$DATA/train" ]; then
  echo "Hinweis: $DATA fehlt, nutze Projektordner." >&2
  echo "         Fuer stabile/schnelle Laeufe: bash projectV1/classification/sync_fast_dataset.sh" >&2
  DATA="projectV1/classification/data_selected"
fi

# train.py setzt bereits: AdamW, Cosine-LR, KEINE Spiegelung (chirale LEGO-Teile)
.venv/bin/python projectV1/classification/train.py \
  --model "$MODEL" \
  --arch "$ARCH" \
  --data "$DATA" \
  --dataset "$DATASET" \
  --epochs "$EPOCHS" --patience "$PATIENCE" --imgsz 224 \
  --batch "$BATCH" --device "$DEVICE" --lr0 "$LR0" \
  --name "$RUN_NAME"
