# UI – Streamlit-Demo der Pipeline

```text
Foto (Kamera oder Upload)
  → Detection (Boxen finden)
  → Zuschnitt (Box + Rand)
  → Klassifikation (Teilenummer je Crop)
  → Teileliste (Nummer × Anzahl, Konfidenz)
```

## Starten

Aus dem Repository-Wurzelverzeichnis:

```bash
source .venv/bin/activate
streamlit run projectV1/UI/app.py
```

On Windows:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run projectV1/UI/app.py
```

Oder mit dem Skript, das auch die Netzwerk-Adresse fürs Handy anzeigt:

```bash
./projectV1/UI/run_app.sh                 # HTTP, im WLAN erreichbar
./projectV1/UI/run_app.sh --https         # HTTPS mit mkcert (Live-Kamera)
./projectV1/UI/run_app.sh --tunnel        # HTTPS über cloudflared
```

Das Skript wechselt selbst in dieses Verzeichnis und findet `.venv` und
`MODELS/` über die Repo-Wurzel.

Beim ersten Start wird `MODELS/` automatisch gefüllt, falls der Ordner leer
ist. Sonst:

```bash
PYTHONPATH=projectV1/UI python -m webapp.core.sync_models
```

## Aufbau

```
projectV1/UI/
├── app.py                       # Streamlit-Einstieg (set_page_config)
├── run_app.sh                   # Startskript (HTTP/HTTPS/Tunnel)
├── README.md
└── webapp/
    ├── core/                    # ohne Streamlit, direkt testbar
    │   ├── config.py            # Pfade, Defaults
    │   ├── image_io.py          # HEIC/TIFF/PNG → RGB
    │   ├── models_registry.py   # scannt MODELS/, liest Sidecar-JSONs
    │   ├── pipeline.py          # Detection → Crop → Klassifikation
    │   └── sync_models.py       # MODELS/ füllen
    └── ui/
        ├── layout.py            # Kopfzeile, automatische Ansicht
        ├── controls.py          # Modellwahl + Einstellungen
        ├── common.py            # Bildquelle, Lauf, Ergebnisdarstellung
        ├── style.py             # CSS (Karten, Pills, Metriken)
        └── views/
            ├── web.py           # Desktop: zwei Spalten
            └── mobile.py        # Handy: eine Spalte, Liste zuerst
```

`core/pipeline.py` importiert kein Streamlit. Damit lässt sich die Pipeline in
einem Skript oder Test aufrufen (aus dem Repo-Wurzelverzeichnis mit
`PYTHONPATH=projectV1/UI`):

```python
from PIL import Image
from ultralytics import YOLO
from webapp.core.models_registry import by_task
from webapp.core import pipeline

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

## Automatische Ansichten

Es gibt **keine manuelle Umschaltung**. Der User-Agent (bzw.
`sec-ch-ua-mobile`) entscheidet:

| | Web | Mobil |
|---|---|---|
| Erkennung | automatisch | automatisch (iPhone, iPad, Android, `mobile`) |
| Layout | Bild links, Ergebnis rechts, Ausschnitte in 4 Spalten | eine Spalte, Teileliste direkt unter dem Bild |
| Modelle | Sidebar dauerhaft sichtbar | eingeklappter Expander „Modelle & Einstellungen“ |
| Ausschnitte | offen | eingeklappt, 2 Spalten |

Beide Ansichten teilen sich `controls.py` und `common.py`; sie unterscheiden
sich nur in der Anordnung.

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
- **Klassifikation:** genau ein Modell. Ein anderes Modell wählt man in der
  Auswahl; die Teileliste bezieht sich immer auf dieses eine Modell.
- **Modelle neu laden** liest `MODELS/` erneut ein, ohne die App zu starten.

Metriken in der Auswahl (z. B. `Top-1 0.93`) kommen aus dem Sidecar und
gelten für den jeweiligen Validierungssplit, **nicht** für das hochgeladene
Foto.

## Set-Empfehlung

Nach der Klassifikation werden die Teilenummern und Mengen des primären Modells
mit den lokalen Rebrickable-Dateien unter
`helper/set_recommender/rebrickable_all_downloads/` verglichen. Kandidaten
kommen aus `seperate set csvs/`: exakte Buckets decken 1–60 Teile ab, danach
folgen die Größenbereiche 60–100, 101–200, 201–300, 301–400 und 401–500. Pro
Set wird die höchste Inventarversion aus `inventories.csv` gewählt.
Nicht-Ersatzteile aus `inventory_parts.csv` werden nach Teilenummer summiert;
Farben und Minifigs werden ignoriert. Es werden bis zu 10 vollständige Sets
empfohlen, zuerst die mit der höchsten Teilezahl. Die Obergrenze ist über
`MAX_RECOMMENDATIONS` in `webapp/core/recommender.py` einstellbar.
Über den Größenregler lässt sich der Teilezahlbereich zwischen 1 und 500
eingrenzen; standardmäßig ist der gesamte Bereich aktiv.
Der Test-Button addiert für eine zusätzliche Empfehlungssuche 20 Teile zu jeder
erkannten Teilenummer; die erkannten Mengen selbst werden nicht verändert.

Beim ersten Aufruf wird ein lokaler SQLite-Index aus `inventories.csv` und
`inventory_parts.csv` erstellt. Weitere Suchen verwenden diesen Index; wenn
sich eine Quelldatei ändert, wird er neu aufgebaut. Es sind weder API-Key noch
Netzwerkzugriff nötig.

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

`core/image_io.py` normalisiert alles auf RGB, bevor die Pipeline es sieht:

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

## Kamera auf dem iPhone

`st.camera_input` nutzt `getUserMedia`. Chrome und Safari erlauben das nur in
einem **sicheren Kontext**: HTTPS oder `localhost`. Öffnest du die App über
`http://172.x.x.x:8501`, fragt der Browser deshalb gar nicht nach der
Kamera-Berechtigung.

Zwei Wege:

1. **Ohne HTTPS (sofort nutzbar):** „Aufnehmen“ öffnet auf dem iPhone den
   Datei-Dialog. Dort **„Foto aufnehmen“** wählen – das ist die native
   iPhone-Kamera und braucht keine Browser-Berechtigung.
2. **Live-Kamera:** App über HTTPS starten.
   - `./projectV1/UI/run_app.sh --https` erzeugt mit `mkcert` ein lokales
     Zertifikat. Die mkcert-Root-CA muss einmal auf dem iPhone installiert
     und unter *Einstellungen → Allgemein → Info → Zertifikatseinstellungen*
     als vertrauenswürdig markiert werden.
   - `./projectV1/UI/run_app.sh --tunnel` startet `cloudflared` und gibt eine
     öffentliche HTTPS-URL aus; dort funktioniert die Live-Kamera ohne
     Zertifikat.

Voraussetzungen: `brew install mkcert` (danach `mkcert -install`) bzw.
`brew install cloudflared`.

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
