# `MODELS/` – was die Web-App anbietet

Die Streamlit-App liest **nur** diesen Ordner. Alles, was hier als `*.pt`
liegt, erscheint in der Modellauswahl. Damit lässt sich ein Modell testen,
ohne den Code anzufassen.

```
MODELS/
├── classification/
│   ├── cls_legosteine-19_yolo26s-cls_224_2026-11-16.pt
│   ├── cls_legosteine-19_yolo26s-cls_224_2026-11-16.json
│   ├── cls_legosteine-20_yolo26s-cls_224_2026-11-16.pt
│   ├── cls_legosteine-19-05_yolo26m-cls_224_2026-11-21.pt
│   └── ...
└── detection/
    ├── yolo26s_obj_det_1stRun.pt
    └── yolo26s_obj_det_1stRun.json
```

Die `.pt`-Dateien sind **nicht** im Git (`.gitignore: *.pt`), die `.json`-Sidecars
schon. Ein frischer Clone hat also den Ordner mit Beschreibungen, aber ohne
Gewichte.

## Füllen

```bash
PYTHONPATH=projectV1/UI python -m webapp.core.sync_models           # Symlinks auf die vorhandenen Modelle
PYTHONPATH=projectV1/UI python -m webapp.core.sync_models --copy    # echte Kopien (z. B. für Deployment)
PYTHONPATH=projectV1/UI python -m webapp.core.sync_models --force   # vorhandene Einträge ersetzen
```

Quellen:

| Ziel | Quelle |
|---|---|
| `MODELS/classification/` | `projectV1/models/*.pt` (veröffentlichte Läufe) |
| `MODELS/detection/` | `projectV1/backend/models/yolo26s_obj_det_1stRun/weights/best.pt` |

Die App ruft `sync_models` beim Start automatisch auf, **wenn** der Ordner
leer ist. Wer ein Modell entfernen will, löscht es hier – es kommt nicht
zurück, solange noch andere Modelle vorhanden sind.

## Ein Modell hinzufügen

1. `.pt` in `classification/` oder `detection/` legen.
2. Optional eine `.json` mit gleichem Namen daneben:

```json
{
  "task": "cls",
  "dataset": "legosteine-19",
  "arch": "yolo26s-cls",
  "imgsz": 224,
  "class_count": 19,
  "classes": ["2654", "3002", "..."],
  "metrics": {"top1": 0.93, "top5": 0.99}
}
```

Ohne JSON liest die App `task`, `names` und die Bildgröße direkt aus dem
Checkpoint (langsamer, aber es funktioniert). Fehlt die JSON und liegt das
Modell nur in `projectV1/models/`, wird auch der Sidecar von dort genommen.

3. In der App **„Modelle neu laden“** drücken.

## Was drin ist (Stand 03.12.2026)

| Modell | Aufgabe | Klassen | imgsz | Notiz |
|---|---|---|---|---|
| `cls_legosteine-19-05_yolo26m-cls_224_2026-11-21` | Klassifikation | 19 | 224 | bester Katalog-Mix, Test 0,90 gesamt / 0,66 eigene Fotos |
| `cls_legosteine-20_yolo26s-cls_224_2026-11-16` | Klassifikation | 20 | 224 | Studio + Handyfotos, Handy-Test 0,68 |
| `cls_legosteine-19_yolo26s-cls_224_2026-11-16` | Klassifikation | 19 | 224 | nur Studio, Handyfotos ungetestet |
| `yolo26s_obj_det_1stRun` | Detection | 1 (`lego_brick`) | 640 | Archiv-Datensatz, mAP50 0,99 – auf Handyfotos deutlich schwächer |

Details zu jedem Lauf: `projectV1/models/README.md` und
`projectV1/classification/README.md`.
