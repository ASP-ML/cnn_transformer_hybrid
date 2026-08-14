import os
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from config import *
from data.dataset import load_fold_subjects, load_subject_epochs, subject_id_to_int
from models.eeg_cnn_transformer import EEGCNNTransformer
from utils.metrics import calculate_strict_global_accuracy
from visualization.plots import plot_class_conditional_attention, plot_subject_saliency_topomap

def main():
    print("=== Iniciando Análisis Post-hoc para Revisores (R3.2, R3.6, R3.7) ===")
    out_dir = Path("ModeloW/nb2_h6")
    os.makedirs(out_dir, exist_ok=True)
    
    y_true_global = []
    y_pred_global = []
    attn_global_list = [] # Store attention for all folds
    
    out_dir_rev = Path("ModeloW/rebuttal_plots")
    os.makedirs(out_dir_rev, exist_ok=True)
    
    subject_accuracies = {} # sid -> dict(correct, total)
    
    for fold in range(1, 6):
        print(f"\nProcesando Fold {fold}...")
        
        # 1. Load subjects
        train_sub, test_sub = load_fold_subjects(FOLDS_JSON, fold)
        train_sub = [s for s in train_sub if subject_id_to_int(s) not in EXCLUDE_SUBJECTS]
        test_sub = [s for s in test_sub if subject_id_to_int(s) not in EXCLUDE_SUBJECTS]
        
        # 2. Load Train (just for normalization stats)
        X_tr_list = []
        for sid in tqdm(train_sub, desc="Cargando train (para stats)"):
            Xs, ys, _ = load_subject_epochs(sid, RESAMPLE_HZ, DO_NOTCH, DO_BANDPASS, DO_CAR, BP_LO, BP_HI)
            if len(ys) > 0: X_tr_list.append(Xs)
        
        X_tr = np.concatenate(X_tr_list, axis=0)
        mean_tr = X_tr.mean(axis=(0, 2), keepdims=True)
        std_tr = X_tr.std(axis=(0, 2), keepdims=True)
        del X_tr, X_tr_list # free RAM
        
        # 3. Load Model
        model_path = out_dir / f"nb2_h6/fold{fold}/model_global_fold{fold}_nb2_h6.pth"
        if not model_path.exists():
            print(f"[WARN] No se encontró el modelo para el fold {fold}. Saltando.")
            continue
            
        model = EEGCNNTransformer(
            n_ch=8, n_cls=2,
            d_model=144, n_heads=6, n_dw_blocks=2, n_layers=1,
            p_drop=0.2, capture_attn=True
        ).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        
        # 4. Predict on Test
        attn_all_fold = []
        for sid in tqdm(test_sub, desc="Evaluando sujetos de test"):
            Xs, ys, sfreq = load_subject_epochs(sid, RESAMPLE_HZ, DO_NOTCH, DO_BANDPASS, DO_CAR, BP_LO, BP_HI)
            if len(ys) == 0: continue
            
            Xs_std = (Xs - mean_tr) / (std_tr + 1e-6)
            X_tensor = torch.tensor(Xs_std, dtype=torch.float32).to(DEVICE)
            
            with torch.no_grad():
                logits = model(X_tensor)
                preds = logits.argmax(dim=1).cpu().numpy()
                attn_list = model.get_last_attention_maps()
                attn = attn_list[0] if attn_list else torch.zeros((len(X_tensor), 6, 960))
                attn_all_fold.append(attn.cpu().numpy() if isinstance(attn, torch.Tensor) else attn)
            
            # Accumulate global stats
            y_true_global.extend(ys)
            y_pred_global.extend(preds)
            
            # Subject specific stats
            correct = np.sum(ys == preds)
            total = len(ys)
            subject_accuracies[sid] = {'correct': correct, 'total': total, 'X_std': Xs_std, 'y': ys}
            
        # 5. Class Conditional Attention (R3.6) for this fold
        y_true_f = np.array(y_true_global[-len(test_sub)*90:]) # approximate back-slice
        y_pred_f = np.array(y_pred_global[-len(test_sub)*90:]) 
        if len(attn_all_fold) > 0:
            attn_cat = np.concatenate(attn_all_fold, axis=0) # (N, n_heads, seq_len)
            # Promediar en cabezales
            attn_mean_heads = attn_cat.mean(axis=1) # (N, seq_len)
            
            # Guardar para el plot global
            attn_global_list.append(attn_mean_heads)
            
            # Extract exactly the labels for this fold
            fold_y_true = np.concatenate([subject_accuracies[s]['y'] for s in test_sub if s in subject_accuracies])
            fold_y_pred = np.concatenate([y_pred_global[-len(fold_y_true):]]) 
            
            plot_class_conditional_attention(attn_mean_heads, fold_y_true, fold_y_pred, out_dir / f"nb2_h6/fold{fold}", tag=f"fold{fold}")
            
    # --- GLOBAL RESULTS ---
    # R3.2: Strict Global Accuracy
    strict_acc = calculate_strict_global_accuracy(y_true_global, y_pred_global)
    print(f"\n[R3.2] Strict Global Accuracy (Total Correct / Total Samples): {strict_acc:.4f} ({strict_acc*100:.2f}%)")
    
    # R3.6: Global Attention (All folds)
    if attn_global_list:
        print(f"\n[R3.6] Generando gráficos de Atención Temporal Condicional Global...")
        attn_global = np.concatenate(attn_global_list, axis=0)
        plot_class_conditional_attention(attn_global, np.array(y_true_global), np.array(y_pred_global), out_dir_rev, tag="GLOBAL")
        print(f"  Guardados en: {out_dir_rev.resolve()}")

    # R3.7: Individual Saliency
    if not subject_accuracies: return
    
    # Calculate accuracy per subject
    for sid, dat in subject_accuracies.items():
        dat['acc'] = dat['correct'] / dat['total']
        
    sorted_subjects = sorted(subject_accuracies.keys(), key=lambda s: subject_accuracies[s]['acc'])
    worst_sid = sorted_subjects[0]
    median_sid = sorted_subjects[len(sorted_subjects)//2]
    best_sid = sorted_subjects[-1]
    
    print("\n[R3.7] Generando mapas de saliencia individual...")
    print(f"  Peor sujeto:   {worst_sid} (Acc: {subject_accuracies[worst_sid]['acc']:.2f})")
    print(f"  Sujeto mediano: {median_sid} (Acc: {subject_accuracies[median_sid]['acc']:.2f})")
    print(f"  Mejor sujeto:  {best_sid} (Acc: {subject_accuracies[best_sid]['acc']:.2f})")
    
    from visualization.plots import make_mne_info_8ch
    info = make_mne_info_8ch(RESAMPLE_HZ if RESAMPLE_HZ else 160.0, ["C3", "C4", "Cz", "CP3", "CP4", "FC3", "FC4", "FCz"])
    
    for label, sid in [("Worst", worst_sid), ("Median", median_sid), ("Best", best_sid)]:
        xb = torch.tensor(subject_accuracies[sid]['X_std'], dtype=torch.float32).to(DEVICE)
        out_path = out_dir_rev / f"saliency_{label}_{sid}.png"
        plot_subject_saliency_topomap(model, xb, info, out_path)
        print(f"  Guardado: {out_path.resolve()}")

    print(f"\n¡Análisis Post-hoc Completado! Revisa la carpeta: {out_dir_rev.resolve()}")

if __name__ == "__main__":
    main()
