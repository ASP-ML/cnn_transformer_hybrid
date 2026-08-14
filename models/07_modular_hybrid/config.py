import os
import torch
from pathlib import Path

# =========================
# RUTAS BASE
# =========================
PROJ = Path(__file__).resolve().parent.parent.parent
DATA_RAW = PROJ / 'data' / 'raw'
FOLDS_JSON = PROJ / 'models' / '00_folds' / 'Kfold5.json'

# =========================
# REPRODUCIBILIDAD
# =========================
RANDOM_STATE = 42

# =========================
# HIPERPARÁMETROS DE ENTRENAMIENTO
# =========================
EPOCHS = 60
BATCH_SIZE = 64
BASE_LR = 5e-4
WARMUP_EPOCHS = 4
PATIENCE = 8

# Split de validación por fold (por sujetos)
VAL_SUBJECT_FRAC = 0.18
VAL_STRAT_SUBJECT = True

# =========================
# PREPROCESAMIENTO GLOBAL
# =========================
RESAMPLE_HZ = None
DO_NOTCH = True
DO_BANDPASS = False
BP_LO, BP_HI = 4.0, 38.0
DO_CAR = False
ZSCORE_PER_EPOCH = False

# =========================
# PARÁMETROS DEL MODELO (CNN-Transformer)
# =========================
D_MODEL = 144
N_HEADS = 6
N_LAYERS = 1
P_DROP = 0.1
P_DROP_ENCODER = 0.1

# Ventana temporal
TMIN, TMAX = -1.0, 5.0

# =========================
# TTA / SUBWINDOW EN TEST
# =========================
SW_MODE = 'tta'   # 'none'|'subwin'|'tta'
SW_ENABLE = True
TTA_SHIFTS_S = [-0.075, -0.05, -0.025, 0.0, 0.025, 0.05, 0.075]
SW_LEN, SW_STRIDE = 4.5, 1.5
COMBINE_TTA_AND_SUBWIN = False

# Sampler balanceado
USE_WEIGHTED_SAMPLER = True

# =========================
# EMA
# =========================
USE_EMA = True
EMA_DECAY = 0.9995

# =========================
# FINE-TUNING
# =========================
FT_N_FOLDS = 4
FT_FREEZE_EPOCHS = 8
FT_UNFREEZE_EPOCHS = 8
FT_PATIENCE = 6
FT_BATCH = 64
FT_LR_HEAD = 1e-3
FT_LR_BACKBONE = 2e-4
FT_WD = 1e-3
FT_AUG = dict(p_jitter=0.25, p_noise=0.25, p_chdrop=0.10, max_jitter_frac=0.02, noise_std=0.02, max_chdrop=1)

# =========================
# DATA AUGMENTATION FLAGS (ABLATIONS)
# =========================
AUG_USE_TIME_SHIFT = True
AUG_USE_GAUSSIAN_NOISE = True
AUG_USE_CHANNEL_MASKING = True

# =========================
# CONFIGURACIÓN DE SUJETOS Y CANALES
# =========================
EXCLUDE_SUBJECTS = {38, 88, 89, 92, 100, 104}
EXPECTED_8 = ['C3','C4','Cz','CP3','CP4','FC3','FC4','FCz']
CLASS_NAMES = ['left', 'right']

# Solo runs de imaginación L/R
IMAGERY_RUNS_LR = {4, 8, 12}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
