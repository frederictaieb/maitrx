#!/bin/bash

# StackScript MAITRX - Ubuntu 24.04 LTS.
# Sans argument : installation complète sur un nouveau Linode.
# --models-only : complète une installation existante, puis redémarre MAITRX.
# --gpu-only : reconstruit uniquement le venv GPU, conserve les modèles et Ollama.
# Le pilote NVIDIA doit déjà fonctionner (nvidia-smi).
# Modèles InsightFace : consulter les conditions d'utilisation des poids
# (recherche non commerciale par défaut) avant le déploiement :
# https://github.com/deepinsight/insightface#license

set -Eeuo pipefail

APP_DIR="/opt/maitrx"
VENV_DIR="$APP_DIR/.venvs/maitrx"
LOG_DIR="/var/log/maitrx"
LOG_FILE="$LOG_DIR/maitrx.log"
INSTALL_LOG="/var/log/maitrx-stackscript.log"
REPO_URL="https://github.com/frederictaieb/maitrx.git"
MODE="${1:-}"
TORCH_VERSION="2.10.0+cu128"
TORCHAUDIO_VERSION="2.10.0+cu128"
PYTORCH_INDEX="https://download.pytorch.org/whl/cu128"
GPU_CONSTRAINTS="/etc/maitrx/constraints-cu128.txt"
GPU_DROPIN="/etc/systemd/system/maitrx.service.d/90-maitrx-cuda12.conf"

if (( EUID != 0 )); then
    echo "Ce script doit être exécuté en root."
    exit 1
fi

case "$MODE" in
    ""|--models-only|--gpu-only) ;;
    *) echo "Usage : $0 [--models-only|--gpu-only]"; exit 2 ;;
esac

export DEBIAN_FRONTEND=noninteractive

# Évite les connexions IPv6 bloquées observées au démarrage sur Linode.
# Les paramètres s'appliquent uniquement aux commandes APT de ce script.
APT_NETWORK_OPTIONS=(
    -o Acquire::ForceIPv4=true
    -o Acquire::http::Timeout=30
    -o Acquire::https::Timeout=30
    -o Acquire::Retries=3
)

# Journal de l'installation et verrou contre les exécutions concurrentes.
touch "$INSTALL_LOG"
chmod 600 "$INSTALL_LOG"
exec > >(tee -a "$INSTALL_LOG") 2>&1
trap 'rc=$?; echo "ERREUR ligne $LINENO (code $rc)"; exit "$rc"' ERR

exec 9>/run/lock/maitrx-stackscript.lock
if ! flock -n 9; then
    echo "Une autre installation MAITRX est déjà en cours."
    exit 1
fi

echo "=== MAITRX : $(date -Is) ==="

# Réessayer si APT est temporairement occupé au premier démarrage.
apt_update() {
    local attempt rc
    for ((attempt = 1; attempt <= 60; attempt++)); do
        if apt-get "${APT_NETWORK_OPTIONS[@]}" -o APT::Update::Error-Mode=any update; then
            return 0
        else
            rc=$?
        fi
        if ((attempt == 60)); then
            return "$rc"
        fi
        echo "APT temporairement indisponible ($attempt/60). Nouvel essai dans 10 secondes."
        sleep 10
    done
}

# Un seul environnement CUDA 12.8 : PyTorch apporte cuBLAS 12 et cuDNN 9.
# Installer PyTorch depuis son index dédié AVANT les autres dépendances.
install_python_dependencies() {
    local existing_cuda
    if [ ! -x "$VENV_DIR/bin/python" ]; then
        runuser -u maitrx -- python3.12 -m venv "$VENV_DIR"
    else
        existing_cuda="$(runuser -u maitrx -- "$VENV_DIR/bin/python" -c '
import importlib.metadata as m
try:
    dist = m.distribution("torch")
except m.PackageNotFoundError:
    print("none")
else:
    print(dist.version)
')"
        if [[ "$existing_cuda" != "none" && "$existing_cuda" != "$TORCH_VERSION" ]]; then
            echo "Venv existant : torch $existing_cuda. Utiliser --gpu-only pour repartir proprement."
            return 1
        fi
        # Ne pas réutiliser un venv contaminé par des bibliothèques CUDA 13.
        if runuser -u maitrx -- "$VENV_DIR/bin/python" -c '
import importlib.metadata as m
import sys
names = {d.metadata["Name"].lower().replace("_", "-") for d in m.distributions() if d.metadata["Name"]}
sys.exit(0 if any(n.endswith("-cu13") for n in names) or "nvidia-cublas" in names else 1)
'; then
            echo "Bibliothèques CUDA 13 détectées. Utiliser --gpu-only."
            return 1
        fi
    fi

    install -d -m 0755 /etc/maitrx
    cat > "$GPU_CONSTRAINTS" <<EOF
torch==$TORCH_VERSION
torchaudio==$TORCHAUDIO_VERSION
ctranslate2==4.9.4
qwen-tts==0.1.1
EOF
    chmod 0644 "$GPU_CONSTRAINTS"

    runuser -u maitrx -- "$VENV_DIR/bin/python" -m pip install --upgrade pip
    runuser -u maitrx -- "$VENV_DIR/bin/python" -m pip install         --index-url "$PYTORCH_INDEX"         "torch==$TORCH_VERSION" "torchaudio==$TORCHAUDIO_VERSION"
    (
        cd "$APP_DIR/apps/maitrx"
        runuser -u maitrx -- "$VENV_DIR/bin/python" -m pip install             -c "$GPU_CONSTRAINTS" -r requirements.txt
    )
    runuser -u maitrx -- "$VENV_DIR/bin/python" -m pip check
}

# Référencer toutes les bibliothèques NVIDIA du venv, jamais celles d'Ollama.
configure_gpu_paths() {
    local purelib
    purelib="$(runuser -u maitrx -- "$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    if [ ! -d "$purelib/nvidia" ]; then
        echo "Bibliothèques NVIDIA absentes du venv."
        return 1
    fi
    GPU_LIBS="$(find "$purelib/nvidia" -type d -name lib -print | sort | paste -sd ':' -)"
    if [ -z "$GPU_LIBS" ]; then
        echo "Aucun répertoire de bibliothèques NVIDIA."
        return 1
    fi
    echo "LD_LIBRARY_PATH=$GPU_LIBS"
}

# Le modèle local est chargé puis une vraie inférence Whisper est exécutée.
# L'itération sur segments est indispensable (transcription paresseuse).
# Test également PyTorch et son cuDNN dans le même processus.
test_gpu() {
    cd "$APP_DIR"
    runuser -u maitrx -- env "LD_LIBRARY_PATH=$GPU_LIBS"         "$VENV_DIR/bin/python" -u - <<'PYTHON'
import ctypes
import numpy as np
import torch
import torchaudio
import ctranslate2
from faster_whisper import WhisperModel
from apps.maitrx.config import WHISPER_MODEL_NAME, WHISPER_MODELS_DIR

print("PyTorch :", torch.__version__, "CUDA :", torch.version.cuda)
assert torch.version.cuda == "12.8", torch.version.cuda
assert torch.cuda.is_available(), "GPU indisponible pour PyTorch"
assert torch.backends.cudnn.is_available(), "cuDNN indisponible pour PyTorch"
assert torch.backends.cudnn.version() >= 90000
ctypes.CDLL("libcublas.so.12")
ctypes.CDLL("libcudnn.so.9")
x = torch.ones((1, 1, 128), device="cuda")
w = torch.ones((1, 1, 3), device="cuda")
torch.nn.functional.conv1d(x, w)
torch.cuda.synchronize()
del x, w
torch.cuda.empty_cache()
print("PyTorch : calcul CUDA réussi.")
assert ctranslate2.get_cuda_device_count() > 0
model = WhisperModel(
    WHISPER_MODEL_NAME,
    device="cuda",
    compute_type="float16",
    download_root=str(WHISPER_MODELS_DIR),
    local_files_only=True,
)
audio = (0.03 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
segments, _ = model.transcribe(audio, language="fr", beam_size=1, vad_filter=False)
list(segments)
print("Faster-Whisper : inférence GPU réussie.")
PYTHON
}

# Remplace le lancement uniquement pour systemd, sans toucher au dépôt Git.
# Même commande uvicorn que run_maitrx.sh, avec chemins CUDA déterministes.
write_gpu_dropin() {
    install -d -m 0755 "$(dirname "$GPU_DROPIN")"
    cat > "$GPU_DROPIN" <<EOF
[Service]
Environment="LD_LIBRARY_PATH=$GPU_LIBS"
ExecStart=
ExecStart=$VENV_DIR/bin/python -m uvicorn apps.maitrx.main:app --host 0.0.0.0 --port 8007
EOF
}

# Réparation d'une instance existante. L'ancien venv est gardé à l'identique
# (restauré à son chemin original en cas d'échec). Pas de téléchargement modèles.
if [ "$MODE" = "--gpu-only" ]; then
    if ! id maitrx >/dev/null 2>&1 || [ ! -x "$VENV_DIR/bin/python" ] ||
       [ ! -f "$APP_DIR/apps/maitrx/requirements.txt" ] ||
       ! systemctl cat maitrx.service >/dev/null 2>&1; then
        echo "MAITRX n'est pas installé. Exécuter le StackScript sans argument."
        exit 1
    fi
    nvidia-smi
    stamp="$(date +%Y%m%d-%H%M%S)-$$"
    VENV_BACKUP="$VENV_DIR.backup-$stamp"
    DROPIN_BACKUP="$VENV_BACKUP.gpu-conf"
    if [ -f "$GPU_DROPIN" ]; then
        cp -a "$GPU_DROPIN" "$DROPIN_BACKUP"
    fi
    SERVICE_STOPPED=0
    rollback_gpu() {
        local rc=$?
        trap - EXIT
        if (( rc != 0 && SERVICE_STOPPED == 1 )); then
            set +e
            echo "Échec de la migration GPU : restauration de l'environnement précédent."
            systemctl stop maitrx.service
            if [ -d "$VENV_BACKUP" ]; then
                if [ -e "$VENV_DIR" ]; then
                    if ! mv "$VENV_DIR" "$VENV_DIR.failed-$stamp"; then
                        echo "Restauration manuelle nécessaire : $VENV_BACKUP"
                        exit 1
                    fi
                fi
                if ! mv "$VENV_BACKUP" "$VENV_DIR"; then
                    echo "Restauration manuelle nécessaire : $VENV_BACKUP"
                    exit 1
                fi
            fi
            if [ -f "$DROPIN_BACKUP" ]; then
                cp -a "$DROPIN_BACKUP" "$GPU_DROPIN" || exit 1
            else
                rm -f "$GPU_DROPIN" || exit 1
            fi
            systemctl daemon-reload && systemctl restart maitrx.service
        fi
        exit "$rc"
    }
    trap rollback_gpu EXIT
    systemctl stop maitrx.service
    SERVICE_STOPPED=1
    mv "$VENV_DIR" "$VENV_BACKUP"
    install_python_dependencies
    configure_gpu_paths
    test_gpu
    write_gpu_dropin
    systemctl daemon-reload
    systemctl restart maitrx.service
    sleep 3
    systemctl --no-pager status maitrx.service
    systemctl is-active --quiet maitrx.service
    SERVICE_STOPPED=0
    trap - EXIT
    echo "=== Migration CUDA 12.8 terminée ==="
    echo "Ancien venv conservé : $VENV_BACKUP"
    exit 0
fi

# Télécharge tous les modèles sans les charger en mémoire.
download_models() {
    cd "$APP_DIR"

    # Le modèle Ollama est lu dans le même config.py que l'application.
    local ollama_model
    ollama_model="$(runuser -u maitrx -- "$VENV_DIR/bin/python" -c         'from apps.maitrx.config import OLLAMA_MODEL; print(OLLAMA_MODEL)')"

    echo "=== Modèle LLM : $ollama_model ==="
    systemctl start ollama.service
    timeout 120 bash -c 'until curl --max-time 5 -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; do sleep 2; done'
    ollama pull "$ollama_model"
    ollama show "$ollama_model" >/dev/null

    # Les chemins et le nom de Whisper viennent de config.py.
    # Tous les fichiers sont écrits par l'utilisateur du service maitrx.
    runuser -u maitrx -- "$VENV_DIR/bin/python" -u - <<'PYTHON'
import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import snapshot_download
from faster_whisper.utils import download_model

from apps.maitrx.config import (
    QWEN_MODEL_PATH,
    WHISPER_MODEL_NAME,
    WHISPER_MODELS_DIR,
    INSIGHTFACE_MODELS_DIR,
    INSIGHTFACE_SWAPPER_MODEL_PATH,
)


def require_files(directory, names):
    directory = Path(directory)
    missing = [
        name for name in names
        if not (directory / name).is_file()
        or (directory / name).stat().st_size == 0
    ]
    if missing:
        raise RuntimeError(f"Fichiers manquants dans {directory}: {missing}")


# 1. Qwen3-TTS : téléchargement du dépôt complet, speech_tokenizer inclus.
# Le dépôt correspond au modèle Base 1.7B utilisé dans le code fourni.
qwen_repo = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
qwen_dir = Path(QWEN_MODEL_PATH)
qwen_dir.mkdir(parents=True, exist_ok=True)

print(f"=== Qwen TTS : {qwen_repo} -> {qwen_dir} ===")
snapshot_download(
    repo_id=qwen_repo,
    local_dir=str(qwen_dir),
    max_workers=4,
)
require_files(qwen_dir, (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
    "speech_tokenizer/config.json",
    "speech_tokenizer/model.safetensors",
    "speech_tokenizer/preprocessor_config.json",
))
print("Qwen TTS : fichiers requis présents.")


# 2. Faster-Whisper : même cache Hugging Face que WhisperModel(download_root=...).
# Ne pas utiliser local_dir=WHISPER_MODELS_DIR : la structure du cache diffère.
whisper_cache = Path(WHISPER_MODELS_DIR)
whisper_cache.mkdir(parents=True, exist_ok=True)
print(f"=== Faster-Whisper : {WHISPER_MODEL_NAME} -> {whisper_cache} ===")

if Path(WHISPER_MODEL_NAME).is_dir():
    whisper_snapshot = Path(WHISPER_MODEL_NAME)
else:
    whisper_snapshot = Path(download_model(
        WHISPER_MODEL_NAME,
        cache_dir=str(whisper_cache),
    ))

require_files(whisper_snapshot, ("config.json", "model.bin", "tokenizer.json"))
if not any(p.is_file() and p.stat().st_size for p in whisper_snapshot.glob("vocabulary.*")):
    raise RuntimeError(f"Vocabulaire Whisper manquant : {whisper_snapshot}")
print(f"Whisper : {whisper_snapshot}")


# 3. InsightFace : sources officielles et empreintes SHA-256 publiées.
# Les poids fournis par InsightFace sont réservés à la recherche
# non commerciale, sauf licence séparée.
BASE_URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo"
BUFFALO_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
SWAPPER_SHA256 = "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"
BUFFALO_FILES = (
    "1k3d68.onnx",
    "2d106det.onnx",
    "det_10g.onnx",
    "genderage.onnx",
    "w600k_r50.onnx",
)

insight_dir = Path(INSIGHTFACE_MODELS_DIR)
buffalo_dir = insight_dir / "models" / "buffalo_l"
swapper_path = Path(INSIGHTFACE_SWAPPER_MODEL_PATH)
buffalo_dir.mkdir(parents=True, exist_ok=True)
swapper_path.parent.mkdir(parents=True, exist_ok=True)

print("InsightFace : vérifier la licence des poids avant utilisation.")

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_verified(filename, target, expected_hash):
    target = Path(target)
    subprocess.run(
        [
            "curl", "--fail", "--location", "--retry", "4",
            "--connect-timeout", "20",
            "--output", str(target), f"{BASE_URL}/{filename}",
        ],
        check=True,
    )
    actual = sha256(target)
    if actual != expected_hash:
        raise RuntimeError(f"SHA-256 non conforme : {filename} ({actual})")


# FaceAnalysis(name="buffalo_l", root=INSIGHTFACE_MODELS_DIR)
# attend précisément insightface/models/buffalo_l/*.onnx.
print(f"=== InsightFace buffalo_l -> {buffalo_dir} ===")

if all((buffalo_dir / name).is_file() and (buffalo_dir / name).stat().st_size
       for name in BUFFALO_FILES):
    print("Pack buffalo_l déjà présent (contrôle de présence).")
else:
    with TemporaryDirectory(prefix=".buffalo-", dir=insight_dir) as work_dir:
        work = Path(work_dir)
        archive = work / "buffalo_l.zip"
        download_verified("buffalo_l.zip", archive, BUFFALO_SHA256)

        # Ne jamais extraire des chemins arbitraires issus d'une archive.
        # Accepte les deux structures : fichiers à la racine ou dossier buffalo_l.
        with ZipFile(archive) as zf:
            for name in BUFFALO_FILES:
                matches = [
                    member for member in zf.infolist()
                    if not member.is_dir() and Path(member.filename).name == name
                ]
                if len(matches) != 1 or matches[0].file_size == 0:
                    raise RuntimeError(f"Fichier absent/ambigu dans buffalo_l.zip : {name}")
                with zf.open(matches[0]) as source, (work / name).open("wb") as target:
                    shutil.copyfileobj(source, target)

        # Ne pas écraser silencieusement des poids existants différents.
        for name in BUFFALO_FILES:
            destination = buffalo_dir / name
            if destination.is_file() and destination.stat().st_size:
                if sha256(destination) != sha256(work / name):
                    raise RuntimeError(f"Poids existant différent, conservé : {destination}")

        for name in BUFFALO_FILES:
            destination = buffalo_dir / name
            if not destination.is_file() or not destination.stat().st_size:
                (work / name).replace(destination)

require_files(buffalo_dir, BUFFALO_FILES)
print("InsightFace buffalo_l : fichiers requis présents.")


# Le runtime cherche inswapper_128.onnx directement dans insightface/.
print(f"=== InsightFace inswapper_128 -> {swapper_path} ===")
if swapper_path.is_file() and swapper_path.stat().st_size:
    if sha256(swapper_path) != SWAPPER_SHA256:
        raise RuntimeError(
            f"Poids existant différent, conservé : {swapper_path}. "
            "Vérifier sa provenance avant de le remplacer."
        )
    print("Inswapper déjà présent, SHA-256 vérifié.")
else:
    with TemporaryDirectory(prefix=".inswapper-", dir=swapper_path.parent) as work_dir:
        target = Path(work_dir) / "inswapper_128.onnx"
        download_verified("inswapper_128.onnx", target, SWAPPER_SHA256)
        target.replace(swapper_path)

require_files(swapper_path.parent, (swapper_path.name,))
print("=== Tous les modèles requis sont présents ===")
PYTHON
}

# Mode de maintenance d'un serveur déjà installé.
if [ "$MODE" = "--models-only" ]; then
    if ! id maitrx >/dev/null 2>&1 || [ ! -x "$VENV_DIR/bin/python" ] ||
       [ ! -f "$APP_DIR/apps/maitrx/config.py" ] ||
       ! systemctl cat maitrx.service >/dev/null 2>&1; then
        echo "MAITRX n'est pas encore installé. Exécuter le StackScript sans argument."
        exit 1
    fi

    if ! command -v ffmpeg >/dev/null 2>&1; then
        apt_update
        apt-get "${APT_NETWORK_OPTIONS[@]}" -o DPkg::Lock::Timeout=600 install -y ffmpeg
    fi

    download_models

    # Le service existant continue de fonctionner pendant les téléchargements.
    # Redémarrage seulement après leur réussite.
    systemctl restart maitrx.service
    sleep 3
    systemctl --no-pager status maitrx.service
    systemctl is-active --quiet maitrx.service
    echo "=== Modèles MAITRX complétés : $(date -Is) ==="
    exit 0
fi

# Installation complète : dépendances Ubuntu 24.04.
apt_update
apt-get "${APT_NETWORK_OPTIONS[@]}" -o DPkg::Lock::Timeout=600 install -y \
    python3.12 python3.12-venv python3-pip \
    git curl ca-certificates zstd \
    sox libsox-fmt-all libgl1 libglib2.0-0t64 libgomp1 ffmpeg logrotate

# Ollama : ne pas réinstaller si le service et la commande existent déjà.
if ! command -v ollama >/dev/null 2>&1 ||
   ! systemctl cat ollama.service >/dev/null 2>&1; then
    curl -fsSL --retry 3 https://ollama.com/install.sh | sh
fi
systemctl enable --now ollama.service

# Utilisateur de service et clone de l'application.
if ! id maitrx >/dev/null 2>&1; then
    useradd --system --user-group --create-home \
        --home-dir /var/lib/maitrx \
        --shell /usr/sbin/nologin maitrx
fi

install -d -m 0755 -o maitrx -g maitrx "$APP_DIR"

if [ ! -d "$APP_DIR/.git" ]; then
    runuser -u maitrx -- git clone "$REPO_URL" "$APP_DIR"
fi

# Dépendances Python GPU sous l'utilisateur dédié.
nvidia-smi
install_python_dependencies
configure_gpu_paths
cd "$APP_DIR"

# Pré-téléchargement et vérification des 5 modèles/ensembles de modèles.
# Aucun modèle n'est chargé simultanément en mémoire pendant cette étape.
download_models

# Évite de déclarer l'installation réussie sans vérifier les calculs GPU.
test_gpu

# Fichiers de logs.
install -d -m 0750 -o root -g maitrx "$LOG_DIR"
touch "$LOG_FILE"
chown maitrx:maitrx "$LOG_FILE"
chmod 640 "$LOG_FILE"

# Service systemd.
cat > /etc/systemd/system/maitrx.service <<EOF
[Unit]
Description=MAITRX Service
Wants=network-online.target
After=network-online.target ollama.service
Requires=ollama.service

[Service]
Type=simple
User=maitrx
Group=maitrx
WorkingDirectory=$APP_DIR

Environment="VIRTUAL_ENV=$VENV_DIR"
Environment="PATH=$VENV_DIR/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
Environment="PYTHONUNBUFFERED=1"

ExecStart=/bin/bash $APP_DIR/run_maitrx.sh

Restart=on-failure
RestartSec=5

StandardOutput=append:$LOG_FILE
StandardError=inherit

[Install]
WantedBy=multi-user.target
EOF

# Rotation et conservation des logs.
cat > /etc/logrotate.d/maitrx <<EOF
$LOG_FILE {
    daily
    maxsize 100M
    rotate 7
    missingok
    notifempty
    compress
    delaycompress
    copytruncate
}
EOF

# MAITRX ne démarre qu'après le téléchargement réussi et les tests GPU.
write_gpu_dropin
systemctl daemon-reload
systemctl enable maitrx.service
systemctl restart maitrx.service

sleep 3
systemctl --no-pager status maitrx.service
systemctl is-active --quiet maitrx.service

echo "=== Installation MAITRX terminée : $(date -Is) ==="
echo "Logs MAITRX : $LOG_FILE"
echo "Logs du déploiement : $INSTALL_LOG"
