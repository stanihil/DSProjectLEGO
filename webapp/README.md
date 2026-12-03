# Web-App – Streamlit-Demo der Pipeline

```text
Foto (Kamera oder Upload)
  → Detection (Boxen finden)
  → Zuschnitt (Box + Rand)
  → Klassifikation (Teilenummer je Crop)
  → Teileliste (Nummer × Anzahl, Konfidenz)
```

## Starten

```bash
source .venv/bin/activate
streamlit run webapp/app.py
```

Beim ersten Start wird `MODELS/` automatisch gefüllt, falls der Ordner leer
ist. Sonst:

```bash
python -m webapp.sync_models
```

## Aufbau

```
webapp/
├── app.py                 # Einstiegspunkt (set_page_config + layout.render)
├── config.py              # Pfade, Defaults
├── image_io.py            # HEIC/TIFF/PNG → RGB (EXIF, Transparenz)
├── models_registry.py     # scannt MODELS/, liest Sidecar-JSONs
├── pipeline.py            # Detection → Crop → Klassifikation (kein Streamlit)
├── sync_models.py         # MODELS/ füllen (Symlinks oder Kopien)
└── ui/
    ├── layout.py          # Kopfzeile, Ansichtsumschaltung, Modell-Container
    ├── controls.py        # Modellwahl + Einstellungen
    ├── common.py          # Bildquelle, Lauf, Ergebnisdarstellung
    ├── style.py           # CSS (Karten, Pills, Metriken)
    ├── web_view.py        # Desktop: zwei Spalten
    └── mobile_view.py     # Handy: eine Spalte, Liste zuerst
```

`pipeline.py` importiert kein Streamlit. Damit lässt sich die Pipeline in
einem Skript oder Test aufrufen:

```python
from PIL import Image
from ultralytics import YOLO
from webapp.models_registry import by_task
from webapp import pipeline

det = by_task("detect")[0]
cls = by_task("classify")[0]
result = pipeline.run(
    Image.open("foto.jpg").convert("RGB"),
    detector=YOLO(det.path.as_posix()),
    detector_spec=det,
    classifiers=[(cls, YOLO(cls.path.as_posix()))],
    settings=pipeline.PipelineSettings(device="mps"),
)
print(pipeline.part_counts(result, cls.key))
```

## Die zwei Ansichten

| | Web | Mobil |
|---|---|---|
| Umschaltung | „Automatisch“ erkennt den User-Agent, sonst manuell oben rechts | |
| Layout | Bild links, Ergebnis rechts, Ausschnitte in 4 Spalten | eine Spalte, Teileliste direkt unter dem Bild |
| Modelle | Sidebar dauerhaft sichtbar | eingeklappter Expander „Modelle & Einstellungen“ |
| Ausschnitte | offen | eingeklappt, 2 Spalten |

Beide Ansichten teilen sich `controls.py` und `common.py`; sie unterscheiden
sich nur in der Anordnung. Die Auswahl bleibt beim Umschalten erhalten.

### Ergebnisdarstellung

- **Bild mit Boxen und Nummern**: jede Box bekommt Nummer, Teilenummer und
  Konfidenz (`3  3010  100%`). Überlappende Labels werden automatisch nach
  oben/unten verschoben.
- **Beschriftung an/aus**: Der Schalter „Klassen im Bild zeigen“ blendet die
  Text-Badges aus; die farbigen Rahmen bleiben stehen. „Konfidenz im Bild
  zeigen“ entfernt nur die Prozentangabe – Nummer und Teilenummer bleiben.
  Beides ist eine reine Anzeigeoption, die Pipeline läuft dafür nicht erneut.
- **Teileliste**: farbige Pills (`3002 ×2`) plus Tabelle mit Anzahl, Ø- und
  min. Konfidenz; darüber Kennzahlen (Teile, verschiedene Nummern, Ø).
- **Ausschnitte**: zwei umschaltbare Ansichten.
  - *Raster*: alle Thumbnails nebeneinander, jeweils mit Nummer und Vorhersage.
  - *Einzeln*: ein Ausschnitt gross, mit ◀/▶ und Auswahlliste. Rechts stehen
    für jedes aktive Modell die Klasse, die Konfidenz und die Top-5.
- **CSV**: alle Boxen mit Koordinaten und Top-1 je aktivem Modell.

## Modelle

Es gibt keine fest verdrahteten Pfade: die App zeigt, was in `MODELS/` liegt.
`sync_models` legt Symlinks auf die veröffentlichten Modelle an. Siehe
`MODELS/README.md`.

- **Detection:** ein Modell. Zusätzlich „keine Detection“ – dann wird das
  ganze Bild als ein Teil klassifiziert (für Einzelstein-Fotos).
- **Klassifikation:** ein oder mehrere Modelle. Bei mehreren bekommt jedes
  einen eigenen Tab mit eigener Teileliste, damit man sie vergleichen kann.
- **Modelle neu laden** liest `MODELS/` erneut ein, ohne die App zu starten.

Metriken in der Auswahl (z. B. `Top-1 0.93`) kommen aus dem Sidecar und
gelten für den jeweiligen Validierungssplit, **nicht** für das hochgeladene
Foto.

## Einstellungen

| Einstellung | Default | Wirkung |
|---|---|---|
| Detection-Konfidenz | 0,25 | höher = weniger Boxen, aber sicherere |
| Rand um die Box | 0,10 | wie viel Umgebung der Crop mitnimmt (Training: 0,06) |
| Gerät | MPS | Apple-GPU; CPU als Fallback |

Die Pipeline gibt die Detektionsboxen **unverändert** weiter: kein
Zusammenlegen, Löschen oder Hinzufügen. Die Teileliste zählt damit genau die
Boxen, die das Modell liefert.

## Bildformate

`image_io.py` normalisiert alles auf RGB, bevor die Pipeline es sieht:

| Eingabe | Behandlung |
|---|---|
| HEIC / HEIF (iPhone) | über `pillow-heif`; ohne das Paket per `sips` (macOS) |
| JPEG / PNG / WEBP / BMP / TIFF | Pillow |
| EXIF-Drehung | wird angewendet (Handyfotos stehen sonst quer) |
| Transparenz (RGBA/LA/P) | auf Weiss zusammengesetzt |
| Animierte GIFs | erstes Frame |

Bei einer HEIC-Datei zeigt die App „HEIC → JPG konvertiert“ und bietet das
konvertierte JPG zum Download an. Defekte Dateien bekommen eine Meldung
statt eines Tracebacks.

## Bekannte Grenzen

- **Der Detektor ist der schwächste Teil.** Er ist auf dem Archiv-Datensatz
  mit hellem Hintergrund trainiert (mAP50 0,99 dort). Auf Handyfotos mit
  Holz-/Tischhintergrund findet er nicht jeden Stein, zerlegt Einzelsteine
  gelegentlich in zwei Boxen oder liefert eine Box, die mehrere Teile
  umfasst. Die App korrigiert das **nicht** per Nachbearbeitung – sie zeigt
  die rohen Boxen. Gegen zu grosse Boxen hilft nur ein besserer Detektor
  bzw. ein passenderes Trainingsset, nicht das Zusammenlegen oder Löschen
  von Boxen.
- **19 Teilenummern.** Alles andere wird auf die ähnlichste der 19 gemappt.
  Die häufigsten Verwechslungen sind Formfamilien: 3002/3003, 3623/3710,
  3666/3710.
- **Konfidenz ist keine Garantie.** Das Modell war schon bei falschen
  Vorhersagen über 95 % sicher; die Teileliste ist ein Vorschlag, kein
  Inventar.
- Die App lädt Modelle pro Prozess einmal (`st.cache_resource`). Beim ersten
  Klick dauert es einige Sekunden.
