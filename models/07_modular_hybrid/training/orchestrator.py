import os, json, torch, time
import numpy as np
from pathlib import Path
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, precision_score, recall_score
from tqdm import tqdm
from config import *
from data.dataset import *
from models.eeg_cnn_transformer import EEGCNNTransformer
from models.training_tools import FocalLoss, ModelEMA
from utils.helpers import *
from utils.metrics import *
from visualization.plots import *
import matplotlib.pyplot as plt
from training.engine import train_one_fold

def run_arch_sweep(device, base_blocks=2, deltas=(-2,0,+2), head_set=(2,4,6), sweep_fold=1):
    """
    Realiza barrido de hiperparámetros (número de bloques y cabezas de atención).
    """
    base_dir = ensure_dir(Path("Barrido"))
    results = []
    run_id = 0
    for dlt in deltas:
        n_blocks = int(np.clip(base_blocks + dlt, 0, 4))
        for nh in head_set:
            if D_MODEL % nh != 0:
                print(f"[SKIP] n_heads={nh} incompatible con D_MODEL={D_MODEL} (no divisible).")
                continue
            run_id += 1
            run_tag = f"nb{n_blocks}_h{nh}"
            print(f"\n=== RUN {run_id} | n_dw_blocks={n_blocks} | n_heads={nh} ===")

            def make_model_for_fold():
                return EEGCNNTransformer(n_ch=8, n_cls=2, d_model=D_MODEL, n_heads=nh,
                                         n_layers=N_LAYERS, p_drop=P_DROP, p_drop_encoder=P_DROP_ENCODER,
                                         n_dw_blocks=n_blocks, capture_attn=True).to(device)
            acc, f1m, ft_acc, cons, met = train_one_fold(
                fold=sweep_fold, device=device,
                model_factory=make_model_for_fold, run_tag=run_tag, out_dir=base_dir,
                save_artifacts=False, do_ft=False
            )
            results.append(dict(
                run=run_id,
                n_dw_blocks=n_blocks,
                n_heads=nh,
                fold=sweep_fold,
                acc=acc,
                f1_macro=f1m,
                ft_acc=ft_acc,
                # === MÉTRICAS EXTENDIDAS EN TEST ===
                precision_macro=met["precision_macro"],
                recall_macro=met["recall_macro"],
                specificity_macro=met["specificity_macro"],
                sensitivity_macro=met["sensitivity_macro"],
                # === CONSUMO ===
                tag=run_tag,
                params_total=cons.get("params_total"),
                params_trainable=cons.get("params_trainable"),
                flops_est=cons.get("flops_est"),
                latency_s=cons.get("latency_s"),
                L=cons.get("L"),
                d=cons.get("d"),
                enc_heads=cons.get("n_heads"),
                enc_layers=cons.get("n_layers"),
            ))

    if len(results):
        summary_path = Path("Barrido") / "summary_sweep.csv"
        fields = list(results[0].keys())
        save_csv_rows(summary_path, fields, results)
        print(f"-> Resumen de barrido (con consumo) actualizado: {summary_path.resolve()}")
    return results

# =========================
# 5 Folds del ganador (con carpetas y resumen)
# =========================
def run_full_5fold_for_config(device, n_blocks, n_heads):
    """
    Entrena y evalúa el modelo en los 5 folds para una configuración específica.
    """
    tag = f"nb{n_blocks}_h{n_heads}"
    base_dir = ensure_dir(Path("ModeloW") / tag)

    acc_folds, f1_folds, ft_acc_folds = [], [], []
    rows = []

    # === NUEVO: listas para costo computacional por fold ===
    train_times, train_mems = [], []
    test_times,  test_mems  = [], []
    params_list, flops_list = [], []

    # Acumuladores para mapas GLOBALES
    saliency_list = []   # Para saliency por fold
    pvals_log_list = []  # Para -log10(p) por fold
    tsne_results_list = []  # Para t-SNE por fold (solo guardamos, no promediamos)

    # Acumulador para matriz de confusión global (suma de las de cada fold)
    global_cm = np.zeros((2, 2), dtype=int)
    
    def factory():
        return EEGCNNTransformer(n_ch=8, n_cls=2, d_model=D_MODEL, n_heads=n_heads,
                                 n_layers=N_LAYERS, p_drop=P_DROP, p_drop_encoder=P_DROP_ENCODER,
                                 n_dw_blocks=n_blocks, capture_attn=True).to(device)

    for fold in range(1, 6):
        acc, f1m, ft_acc, cons, met = train_one_fold(
            fold, device, model_factory=factory, run_tag=tag, out_dir=base_dir
        )
        # Acumular matriz de confusión de este fold en la matriz GLOBAL
        if met is not None and "cm" in met:
            global_cm += np.array(met["cm"], dtype=int)
        acc_folds.append(acc); f1_folds.append(f1m)
        ft_acc_folds.append(ft_acc if ft_acc == ft_acc else np.nan)

        # === NUEVO: guardar consumo de este fold ===
        train_times.append(cons.get("train_time_s"))
        train_mems.append(cons.get("train_mem_mb"))
        test_times.append(cons.get("test_time_s"))
        test_mems.append(cons.get("test_mem_mb"))
        params_list.append(cons.get("params_total"))
        flops_list.append(cons.get("flops_est"))

        rows.append(dict(
            tag=tag, fold=fold, acc=acc, f1_macro=f1m, ft_acc=ft_acc,
            params_total=cons.get("params_total"),
            params_trainable=cons.get("params_trainable"),
            flops_est=cons.get("flops_est"),
            latency_s=cons.get("latency_s"),
            L=cons.get("L"), d=cons.get("d"),
            enc_heads=cons.get("n_heads"), enc_layers=cons.get("n_layers")
        ))

        # Cargar mapas de interpretabilidad de este fold para promedio GLOBAL
        try:
            fold_dir = base_dir / tag / f"fold{fold}"
            # Cargar saliency
            sal_path = fold_dir / f"saliency_channels_fold{fold}_{tag}.npy"
            if sal_path.exists():
                saliency_list.append(np.load(sal_path))
            
            # Cargar -log10(p)
            pvals_path = fold_dir / f"pvals_log_channels_fold{fold}_{tag}.npy"
            if pvals_path.exists():
                pvals_log_list.append(np.load(pvals_path))
                
            # Cargar t-SNE (solo para referencia, no promediamos)
            tsne_path = fold_dir / f"tsne_results_fold{fold}_{tag}.npy"
            if tsne_path.exists():
                tsne_results_list.append(np.load(tsne_path))
        except Exception as e:
            print(f"[WARN] No se pudieron cargar mapas para fold {fold}: {e}")

    acc_mean = float(np.nanmean(acc_folds))
    f1_mean  = float(np.nanmean(f1_folds))
    ft_mean  = float(np.nanmean(ft_acc_folds))
    delta_mean = float(ft_mean - acc_mean) if not np.isnan(ft_mean) else np.nan

    summary_path = base_dir / f"summary_{tag}.csv"
    save_csv_rows(summary_path, list(rows[0].keys()), rows)
    print(f"-> Resumen 5-fold guardado: {summary_path.resolve()}")

    print("\n============================================================")
    print(f"RESULTADOS FINALES [{tag}] (2 clases: left/right)")
    print("============================================================")
    print("Global folds (ACC):", [f"{a:.4f}" for a in acc_folds])
    print("Global mean ACC:   ", f"{acc_mean:.4f}")
    print("F1 folds (MACRO):  ", [f"{f:.4f}" for f in f1_folds])
    print("F1 mean (MACRO):   ", f"{f1_mean:.4f}")
    if not np.isnan(ft_mean):
        print("FT folds (ACC):    ", [("nan" if np.isnan(a) else f"{a:.4f}") for a in ft_acc_folds])
        print("FT mean (ACC):     ", f"{ft_mean:.4f}")
        print("Δ(FT-Global) mean: ", f"{delta_mean:+.4f}")
    else:
        print("FT mean (ACC): N/A")

    # ========================================================
    # Tabla de métricas computacionales tipo paper
    # ========================================================

    tt = np.array([t for t in train_times if t is not None], dtype=float)
    tm = np.array([m for m in train_mems if m is not None], dtype=float)

    train_time_mean = float(tt.mean()) if len(tt) else float('nan')
    train_time_std  = float(tt.std(ddof=0)) if len(tt) else float('nan')
    train_mem_mean  = float(tm.mean()) if len(tm) else float('nan')
    train_mem_std   = float(tm.std(ddof=0)) if len(tm) else float('nan')

    # Para test tomamos el primer fold válido (single run)
    test_time = next((float(t) for t in test_times if t is not None), float('nan'))
    test_mem  = next((float(m) for m in test_mems if m is not None), float('nan'))

    # Modelo (mismo en todos los folds)
    params_total = next((p for p in params_list if p is not None), 0)
    flops_est    = next((f for f in flops_list if f is not None), 0)

    params_m = params_total / 1e6
    flops_g  = flops_est / 1e9

    print("\n================ Computational metrics ================")
    print(f"Model tag: {tag}")
    print("Phase        time (s)           memory (MB)        FLOPs (g)   params (m)")
    print("-----------  -----------------  -----------------  ----------  ----------")
    print(f"model specs  N/A                N/A                 {flops_g:8.3f}   {params_m:8.3f}")
    print(f"train        {train_time_mean:6.2f} ({train_time_std:5.2f})   {train_mem_mean:7.1f} ({train_mem_std:5.1f})     N/A        N/A")
    print(f"test         {test_time:6.2f}              {test_mem:7.1f}              N/A        N/A")

    comp_rows = [
        dict(phase="model_specs",
             time_mean_s=None, time_std_s=None,
             mem_mean_mb=None, mem_std_mb=None,
             flops_g=flops_g, params_m=params_m),
        dict(phase="train",
             time_mean_s=train_time_mean, time_std_s=train_time_std,
             mem_mean_mb=train_mem_mean, mem_std_mb=train_mem_std,
             flops_g=None, params_m=None),
        dict(phase="test",
             time_mean_s=test_time, time_std_s=None,
             mem_mean_mb=test_mem, mem_std_mb=None,
             flops_g=None, params_m=None),
    ]

    comp_path = base_dir / f"computational_{tag}.csv"
    save_csv_rows(comp_path,
                  fieldnames=list(comp_rows[0].keys()),
                  rows=comp_rows)
    print(f"-> Tabla de métricas computacionales guardada en: {comp_path.resolve()}")
    
    # ========================================================
    # Matriz de confusión GLOBAL (5 folds concatenados)
    # ========================================================
    try:
        cm_global_png = base_dir / f"confusion_global_allfolds_{tag}.png"
        plot_confusion_with_text(
            cm=global_cm,
            class_names=CLASS_NAMES,
            out_path=cm_global_png,
            cmap='Blues'
        )
        print(f"-> Matriz de confusión GLOBAL guardada: {cm_global_png}")
    except Exception as e:
        print(f"[WARN] No se pudo generar la matriz de confusión global: {e}")

    # ========================================================
    # Curva de LOSS GLOBAL (promedio sobre los 5 folds)
    # ========================================================
    try:
        histories = []
        for fold in range(1, 6):
            hist_path = base_dir / tag / f"fold{fold}" / f"history_fold{fold}_{tag}.npz"
            if not hist_path.exists():
                print(f"[WARN] History no encontrado para fold {fold}: {hist_path}")
                continue
            data = np.load(hist_path)
            hist = {
                "ep":      data["ep"],
                "tr_loss": data["tr_loss"],
                "val_loss": data["val_loss"],
            }
            histories.append(hist)

        if len(histories) > 0:
            # Longitud máxima de epochs entre los folds
            max_len = max(h["ep"].shape[0] for h in histories)
            epochs = np.arange(1, max_len + 1)

            mean_tr = []
            mean_val = []

            for i in range(max_len):
                tr_vals = [h["tr_loss"][i] for h in histories if h["tr_loss"].shape[0] > i]
                val_vals = [h["val_loss"][i] for h in histories if h["val_loss"].shape[0] > i]
                if len(tr_vals) == 0 or len(val_vals) == 0:
                    break  # ya no hay más epochs comunes
                mean_tr.append(np.mean(tr_vals))
                mean_val.append(np.mean(val_vals))

            epochs = epochs[:len(mean_tr)]
            mean_tr = np.array(mean_tr)
            mean_val = np.array(mean_val)

            fig, ax = plt.subplots(figsize=(IEEE_COL_W * 1.4, IEEE_COL_W * 0.9))
            ax.plot(epochs, mean_tr, 'k-', linewidth=1.5, label='Training Loss (mean)')
            ax.plot(epochs, mean_val, 'k--', linewidth=1.5, label='Validation Loss (mean)')
            all_vals = list(mean_tr) + list(mean_val)
            y_min = min(all_vals) * 0.90
            y_max = max(all_vals) * 1.05
            ax.set_ylim(y_min, y_max)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend(frameon=True, edgecolor="black")
            out_pdf = base_dir / f"training_curve_global_{tag}.pdf"
            plt.tight_layout()
            ieee_savefig(fig, out_pdf, vector=True)
            print(f"-> Curva de loss GLOBAL guardada: {out_pdf}")
        else:
            print("[WARN] No se encontraron historiales para construir curva global.")
    except Exception as e:
        print(f"[WARN] No se pudo generar la curva de loss global: {e}")

    # ========================================================
    # MAPAS GLOBALES (promedio de los 5 folds)
    # ========================================================
    try:
        # Crear info para topomaps
        info_topo_global = make_mne_info_8ch(160.0, EXPECTED_8)
        
        # 1. Topomap GLOBAL de saliency (promedio 5 folds)
        if len(saliency_list) > 0:
            sal_mean = np.mean(np.stack(saliency_list, axis=0), axis=0)   # (C,)
            topo_sal_global_png = base_dir / f"topomap_saliency_GLOBAL_{tag}.png"
            plot_topomap_from_values(
                sal_mean,
                info_topo_global,
                out_path=topo_sal_global_png,
                cmap="Reds",
                cbar_label="Normalized Saliency"
            )
            print(f"-> Topomap GLOBAL de saliency guardado: {topo_sal_global_png}")
        
        # 2. Topomap GLOBAL de -log10(p) (promedio 5 folds)
        if len(pvals_log_list) > 0:
            pvals_log_mean = np.mean(np.stack(pvals_log_list, axis=0), axis=0)   # (C,)
            topo_p_global_png = base_dir / f"topomap_log10p_GLOBAL_{tag}.png"
            plot_topomap_from_values(
                pvals_log_mean,
                info_topo_global,
                out_path=topo_p_global_png,
                cmap="viridis",
                cbar_label="$-\\log_{10}(p)$"
            )
            print(f"-> Topomap GLOBAL de -log10(p) guardado: {topo_p_global_png}")
        
        # 3. t-SNE GLOBAL usando CLS embeddings del último fold
        if len(tsne_results_list) > 0:
            # Usar el t-SNE del último fold como representativo
            tsne_representative = tsne_results_list[-1]
            
            # Cargar etiquetas correspondientes (del último fold)
            fold_dir = base_dir / tag / f"fold5"
            
            # Cargar y_te del fold 5 (si existe guardado)
            y_te_fold5_path = fold_dir / "y_te.npy"
            if y_te_fold5_path.exists():
                y_te_fold5 = np.load(y_te_fold5_path)
                # Tomar las mismas muestras que usamos para t-SNE
                rng = np.random.RandomState(RANDOM_STATE)
                n_tsne_samples = min(1000, len(y_te_fold5))
                indices = rng.choice(len(y_te_fold5), n_tsne_samples, replace=False)
                y_tsne_global = y_te_fold5[indices]
                
                tsne_global_png = base_dir / f"tsne_cls_GLOBAL_{tag}.png"
                plot_tsne(
                    tsne_representative,
                    y_tsne_global,
                    out_path=tsne_global_png
                )
                print(f"-> t-SNE GLOBAL (CLS embeddings) guardado: {tsne_global_png}")
                
    except Exception as e:
        print(f"[WARN] No se pudieron generar mapas GLOBALES: {e}")

# =========================
# MAIN
