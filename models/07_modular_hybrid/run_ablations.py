import sys
import argparse
from pathlib import Path
import csv
import torch
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))

from config import DEVICE, D_MODEL, N_HEADS, N_LAYERS, P_DROP, P_DROP_ENCODER
import config
from training.engine import train_one_fold
import training.engine
from models.eeg_cnn_transformer import EEGCNNTransformer
from models.ablations import EEGCNNTransformer_NoDepthwise
from utils.helpers import ensure_dir
from data.dataset import augment_batch as orig_augment_batch

def compute_model_flops(model, input_shape=(1, 8, 960), device='cpu'):
    """Calcula FLOPs usando forward hooks para Conv1d y Linear."""
    flops = 0
    hooks = []
    
    def conv1d_hook(module, input, output):
        nonlocal flops
        in_c = input[0].shape[1]
        out_c = output.shape[1]
        out_l = output.shape[2]
        k = module.kernel_size[0]
        groups = module.groups
        flops += input[0].shape[0] * out_c * out_l * (in_c // groups) * k

    def linear_hook(module, input, output):
        nonlocal flops
        in_f = module.in_features
        out_f = module.out_features
        n_elements = np.prod(input[0].shape[:-1])
        flops += n_elements * in_f * out_f
        
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv1d):
            hooks.append(module.register_forward_hook(conv1d_hook))
        elif isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
            
    # Dummy pass
    model.eval()
    with torch.no_grad():
        dummy_input = torch.zeros(*input_shape, device=device)
        _ = model(dummy_input)
        
    for h in hooks:
        h.remove()
        
    return flops

def run_experiment(exp_name, factory_fn, results_csv):
    """
    Ejecuta k-fold para un experimento y guarda resultados incrementalmente.
    """
    print(f"\n========================================")
    print(f"=== INICIANDO EXPERIMENTO: {exp_name} ===")
    print(f"========================================")
    
    out_dir = ensure_dir(Path("Ablaciones") / exp_name)
    
    file_exists = Path(results_csv).exists()
    
    for fold in range(1, 6):
        print(f"\n--- {exp_name} | Fold {fold} ---")
        try:
            acc, f1m, ft_acc, cons, met = train_one_fold(
                fold=fold, device=DEVICE, model_factory=factory_fn, 
                run_tag=exp_name, out_dir=out_dir
            )
            
            # Instanciar el modelo para calcular FLOPs reales (CNN + Transformer)
            model = factory_fn()
            model.eval()
            
            # Calcular parámetros
            params_total = sum(p.numel() for p in model.parameters())
            
            # Calcular FLOPs reales
            flops_real = compute_model_flops(model, input_shape=(1, 8, 960), device=DEVICE)
            gflops = flops_real / 1e9
            
            row = {
                "Experiment": exp_name,
                "Fold": fold,
                "Accuracy": acc,
                "F1_Score": f1m,
                "Total_Params": params_total,
                "GFLOPs": gflops
            }
            
            # Guardado incremental
            with open(results_csv, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not file_exists:
                    writer.writeheader()
                    file_exists = True
                writer.writerow(row)
                
            print(f"-> Fold {fold} completado. Acc: {acc:.4f}, F1: {f1m:.4f}")
        except Exception as e:
            print(f"[ERROR] Fallo en {exp_name} Fold {fold}: {e}")

def main():
    results_csv = ensure_dir(Path("Ablaciones")) / "ablations_results.csv"
    print(f"Los resultados se guardarán incrementalmente en: {results_csv}")
    
    # --- MODELO BASE (Todas las aumentaciones encendidas) ---
    # El usuario solicitó ejecutar solo este para tener la referencia (aprox 81.7%)
    def patch_aug(time_s, noise_g, mask_c):
        def patched_augment_batch(xb, **kwargs):
            return orig_augment_batch(xb, use_time_shift=time_s, use_gaussian_noise=noise_g, use_channel_masking=mask_c)
        training.engine.augment_batch = patched_augment_batch

    # --- 1. R3.3: Ablación Arquitectónica (Sin Depthwise) ---
    def factory_no_depthwise():
        return EEGCNNTransformer_NoDepthwise(
            n_ch=8, n_cls=2, d_model=D_MODEL, n_heads=6,
            n_layers=N_LAYERS, p_drop=P_DROP, p_drop_encoder=P_DROP_ENCODER,
            n_dw_blocks=2, capture_attn=False
        ).to(DEVICE)
    
    # IMPORTANTE: Para Arquitectura, usamos las aumentaciones base (TODAS ON)
    patch_aug(True, True, True)
    run_experiment("Arch_NoDepthwise", factory_no_depthwise, results_csv)

    def factory_original():
        return EEGCNNTransformer(
            n_ch=8, n_cls=2, d_model=D_MODEL, n_heads=6,
            n_layers=N_LAYERS, p_drop=P_DROP, p_drop_encoder=P_DROP_ENCODER,
            n_dw_blocks=2, capture_attn=False
        ).to(DEVICE)

    patch_aug(True, True, True)
    run_experiment("Base_Model", factory_original, results_csv)
    
    # --- 2. R3.9: Ablaciones de Data Augmentation ---
    
    # 2.1 Sin Aumentación
    patch_aug(False, False, False)
    run_experiment("Aug_None", factory_original, results_csv)
    
    # 2.2 Solo Time Shift
    patch_aug(True, False, False)
    run_experiment("Aug_OnlyTimeShift", factory_original, results_csv)
    
    # 2.3 Solo Gaussian Noise
    patch_aug(False, True, False)
    run_experiment("Aug_OnlyGaussianNoise", factory_original, results_csv)
    
    # 2.4 Solo Channel Masking
    patch_aug(False, False, True)
    run_experiment("Aug_OnlyChannelMasking", factory_original, results_csv)
    
    print("\n================================================")
    print("=== TODOS LOS EXPERIMENTOS SE HAN COMPLETADO ===")
    print(f"Resultados guardados en: {results_csv}")
    print("================================================")

if __name__ == "__main__":
    main()
