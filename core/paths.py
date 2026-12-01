"""Projenin tüm dosya yolları tek yerde. Klasör yapısı değişirse yalnızca burası güncellenir.

    data/    kalıcı durum ve kullanıcı ayarları (state.json, rsi_scan_state.json, ...) — GitHub Actions bunları commit'ler
    cache/   yeniden indirilebilen önbellek (mum CSV'leri, Fear & Greed, MVRV, coin listesi) — git'e girmez
    logs/    çalışma kayıtları — git'e girmez
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
LOG_DIR = ROOT / "logs"
ENV_FILE = ROOT / ".env"
CONFIG_FILE = ROOT / "config.yaml"

for _d in (DATA_DIR, CACHE_DIR):
    _d.mkdir(exist_ok=True)
