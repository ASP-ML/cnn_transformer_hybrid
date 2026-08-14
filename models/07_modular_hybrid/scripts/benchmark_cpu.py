import os
import sys
import time
import torch
import numpy as np
from pathlib import Path

# Añadimos la ruta de la versión modular para poder cargar los componentes
sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.eeg_cnn_transformer import EEGCNNTransformer
from utils.helpers import count_params, estimate_transformer_flops

def main():
    print("=== EEG CNN-Transformer CPU Benchmark ===")
    
    # 1. Forzar explícitamente CPU y un solo hilo de ejecución
    device = torch.device("cpu")
    torch.set_num_threads(1)
    print(f"Device: {device}")
    print(f"Threads activos de PyTorch: {torch.get_num_threads()}")
    
    # 2. Instanciar el modelo CNN-Transformer
    model = EEGCNNTransformer(
        n_ch=8, n_cls=2,
        d_model=144, n_heads=6, n_dw_blocks=2, n_layers=1,
        p_drop=0.2, capture_attn=False
    ).to(device)
    
    # Intentar cargar los pesos entrenados del Fold 1
    weights_path = Path("models/07_modular_hybrid/ModeloW/nb2_h6/nb2_h6/fold1/model_global_fold1_nb2_h6.pth")
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Pesos cargados exitosamente desde: {weights_path}")
    else:
        print("[WARN] No se encontraron pesos pre-entrenados en la ruta esperada. Corriendo benchmark con inicialización aleatoria.")
        
    model.eval()
    
    # 3. Crear tensor dummy de entrada [1, 8, 960]
    # Representa 1 trial de EEG, 8 canales motores, 960 muestras (6 segundos a 160Hz)
    dummy_input = torch.randn(1, 8, 960, dtype=torch.float32, device=device)
    
    # 4. Warm-up (10 pasadas)
    print("Realizando 10 pasadas de warm-up...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
            
    # 5. Medir latencia (100 pasadas)
    print("Midiendo latencia sobre 100 pasadas de inferencia...")
    latencies = []
    with torch.no_grad():
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000) # Conversión a milisegundos
            
    mean_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    
    # 6. Calcular parámetros y FLOPs del modelo
    params_total = count_params(model, trainable_only=False)
    params_trainable = count_params(model, trainable_only=True)
    
    # Estimación de FLOPs usando la fórmula del Transformer con L=121 (120 de secuencia + 1 token CLS)
    flops_est = estimate_transformer_flops(L=121, d=144, n_heads=6, n_layers=1)
    gflops = flops_est / 1e9
    
    # Imprimir especificaciones
    print("\n" + "="*30)
    print("   RESULTADOS DEL BENCHMARK")
    print("="*30)
    print(f"Parámetros Totales:      {params_total:,}")
    print(f"Parámetros Entrenables:  {params_trainable:,}")
    print(f"FLOPs Estimados (M):     {flops_est/1e6:.2f} MFLOPs")
    print(f"GFLOPs:                  {gflops:.4f} GFLOPs")
    print(f"Latencia Promedio (CPU): {mean_latency:.2f} ms (+/- {std_latency:.2f} ms)")
    print(f"Throughput de Inferencia:{1000/mean_latency:.2f} Hz (trials/segundo)")
    print("="*30)

if __name__ == "__main__":
    main()
