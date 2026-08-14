from data.dataset import *
from config import *
import os
import random
import csv
import time
from pathlib import Path
import numpy as np
import torch

def seed_everything(seed: int = 42):
    """
    Establece semillas para todas las bibliotecas de aleatoriedad
    para garantizar reproducibilidad completa.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

def seed_worker(worker_id: int, base_seed: int = 42):
    """
    Función para inicializar workers de DataLoader con semilla.
    """
    worker_seed = base_seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def count_params(model, trainable_only=False):
    """
    Cuenta el número de parámetros de un modelo PyTorch.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def estimate_transformer_flops(L, d, n_heads, n_layers):
    """
    Estima los FLOPs de la parte Transformer del modelo.
    """
    # Aproximación básica de FLOPs para self-attention
    attn_flops = 4 * L * (d ** 2) + 2 * (L ** 2) * d
    ff_flops = 8 * L * (d ** 2)
    return n_layers * (attn_flops + ff_flops)

def benchmark_latency(model, X_sample, device, n_warm=10, n_runs=50):
    """
    Mide la latencia de inferencia del modelo.
    """
    model.eval()
    xb = torch.as_tensor(X_sample, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        for _ in range(n_warm):
            _ = model(xb)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_runs):
            _ = model(xb)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
    return (t1 - t0) / n_runs

def ensure_dir(p: Path):
    """Asegura que el directorio exista y devuelve la ruta."""
    p.mkdir(parents=True, exist_ok=True)
    return p

def make_run_dirs(base_dir: Path, tag: str, fold: int):
    """
    Devuelve (run_dir, fold_dir).
    """
    run_dir = ensure_dir(base_dir / tag)
    fold_dir = ensure_dir(run_dir / f"fold{fold}")
    return run_dir, fold_dir

def save_csv_rows(csv_path: Path, fieldnames: list, rows: list):
    """
    Guarda una lista de diccionarios en un archivo CSV.
    """
    file_exists = csv_path.exists()
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def build_subject_label_map(subject_ids):
    """
    Construye mapa de etiquetas dominantes por sujeto para estratificación.
    """
    y_dom_list = []
    for sid in subject_ids:
        Xs, ys, _ = load_subject_epochs(sid, RESAMPLE_HZ, DO_NOTCH, DO_BANDPASS, DO_CAR, BP_LO, BP_HI)
        if len(ys) == 0:
            y_dom_list.append(-1)
            continue
        binc = np.bincount(ys, minlength=2)
        y_dom = int(np.argmax(binc))
        y_dom_list.append(y_dom)
    return np.array(y_dom_list, dtype=int)

# =========================
# Barrido (con carpetas y resumen)
# =========================
