#!/usr/bin/env bash
# Spiegelt den Klassifikations-Datensatz vom Projektlaufwerk (/mnt/c, DrvFs)
# auf das schnelle Linux-Dateisystem.
#
# Hintergrund: Unter WSL liefert cv2 auf /mnt/c sporadisch None (Windows-Filter
# greifen kurz ein). Ultralytics bricht dann mit "Image Not Found" ab, obwohl
# die Datei existiert. Auf ext4 ist das stabil und deutlich schneller.
#
#   bash projectV1/classification/sync_fast_dataset.sh
#   DATA=/root/datasets/legosteine-20-selected bash projectV1/classification/train_selected.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

SRC="${SRC:-projectV1/classification/data_selected}"
DST="${DST:-$HOME/datasets/legosteine-20-selected}"

if [ ! -d "$SRC/train" ]; then
  echo "Quelle fehlt: $SRC/train" >&2
  exit 1
fi

mkdir -p "$DST"
rsync -a --delete --exclude='*.cache' "$SRC"/ "$DST"/

echo "Synchronisiert: $SRC -> $DST"
echo "Dateien: $(find "$DST" -type f ! -name '*.cache' | wc -l)"
du -sh "$DST" | awk '{print "Groesse: "$1}'
