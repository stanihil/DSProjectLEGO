#!/usr/bin/env bash
# Startet die Web-App. Standardmässig HTTP im WLAN; --https/--tunnel für
# die Live-Kamera auf dem iPhone (getUserMedia braucht einen sicheren Kontext).
set -euo pipefail

UI_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$UI_DIR/../.." && pwd)"
cd "$UI_DIR"

MODE="http"
PORT="8501"

usage() {
  cat <<'EOF'
Nutzung: projectV1/UI/run_app.sh [--https | --tunnel] [--port N]

  (ohne Option)  HTTP im WLAN (Desktop + iPhone-Datei-Dialog)
  --https        HTTPS mit mkcert (Live-Kamera auf dem iPhone)
  --tunnel       HTTPS über cloudflared (öffentliche URL, kein Zertifikat)
  --port N       anderer Port als 8501
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --https) MODE="https"; shift ;;
    --tunnel) MODE="tunnel"; shift ;;
    --port) PORT="${2:?--port braucht eine Zahl}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unbekannte Option: $1"; usage; exit 1 ;;
  esac
done

if [[ ! -d "$REPO_ROOT/.venv" ]]; then
  echo "Fehler: $REPO_ROOT/.venv fehlt. Zuerst die Abhängigkeiten installieren."
  exit 1
fi

# shellcheck disable=SC1091
source "$REPO_ROOT/.venv/bin/activate"

if ! python -c "import streamlit" >/dev/null 2>&1; then
  echo "Fehler: Streamlit ist im venv nicht installiert."
  exit 1
fi

# Modelle nur anlegen, wenn der Ordner leer ist; Fehler hier sind nicht fatal.
python -m webapp.core.sync_models >/dev/null 2>&1 || true

LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || true)"
if [[ -z "$LAN_IP" ]]; then
  LAN_IP="$(ipconfig getifaddr en1 2>/dev/null || true)"
fi

ARGS=(run app.py --server.address 0.0.0.0 --server.port "$PORT"
      --browser.gatherUsageStats false)

case "$MODE" in
  http)
    echo "Desktop:  http://localhost:$PORT"
    if [[ -n "$LAN_IP" ]]; then
      echo "iPhone:   http://$LAN_IP:$PORT"
    fi
    echo "Hinweis:  Live-Kamera braucht HTTPS. Über HTTP öffnet „Aufnehmen“"
    echo "          den iPhone-Datei-Dialog mit „Foto aufnehmen“."
    exec streamlit "${ARGS[@]}"
    ;;

  https)
    if ! command -v mkcert >/dev/null 2>&1; then
      cat <<'EOF'
mkcert fehlt:
  brew install mkcert
  mkcert -install
Danach erneut: projectV1/UI/run_app.sh --https
EOF
      exit 1
    fi
    if [[ -z "$LAN_IP" ]]; then
      echo "Warnung: keine LAN-IP gefunden, Zertifikat nur für localhost."
      NAMES=(localhost 127.0.0.1)
      URL="https://localhost:$PORT"
    else
      NAMES=("$LAN_IP" localhost 127.0.0.1)
      URL="https://$LAN_IP:$PORT"
    fi
    mkdir -p .cert
    mkcert -cert-file .cert/cert.pem -key-file .cert/key.pem "${NAMES[@]}"
    echo "URL:       $URL"
    echo "iPhone:    $URL"
    echo "Zertifikat: $(mkcert -CAROOT)/rootCA.pem einmal auf dem iPhone"
    echo "            installieren und unter Einstellungen → Allgemein → Info"
    echo "            → Zertifikatseinstellungen als vertrauenswürdig markieren."
    ARGS+=(--server.sslCertFile .cert/cert.pem
           --server.sslKeyFile .cert/key.pem)
    exec streamlit "${ARGS[@]}"
    ;;

  tunnel)
    if ! command -v cloudflared >/dev/null 2>&1; then
      echo "cloudflared fehlt: brew install cloudflared"
      exit 1
    fi
    LOG="${TMPDIR:-/tmp}/lego-streamlit.log"
    echo "Starte Streamlit auf Port $PORT und einen Cloudflare-Tunnel …"
    echo "Die öffentliche HTTPS-URL erscheint unten."
    streamlit "${ARGS[@]}" >"$LOG" 2>&1 &
    STREAMLIT_PID=$!
    trap 'kill "$STREAMLIT_PID" 2>/dev/null || true' EXIT
    sleep 4
    cloudflared tunnel --url "http://localhost:$PORT"
    ;;
esac
