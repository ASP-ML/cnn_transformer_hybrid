import argparse
import sys
from pathlib import Path

# Añadimos el directorio base al path para que Python encuentre los módulos internos
sys.path.append(str(Path(__file__).resolve().parent))

from config import DEVICE
from training.orchestrator import run_full_5fold_for_config, run_arch_sweep

def main():
    parser = argparse.ArgumentParser(description="Ejecutar entrenamiento Modular Híbrido CNN-Transformer")
    parser.add_argument("--n_blocks", type=int, default=2, help="Número de bloques del Transformer")
    parser.add_argument("--n_heads", type=int, default=6, help="Número de cabezales de atención")
    parser.add_argument("--sweep", action="store_true", help="Ejecutar barrido de arquitecturas (arch sweep)")
    
    args = parser.parse_args()

    print(f"=== Inicializando EEG Clasificador ===")
    print(f"DEVICE: {DEVICE}")

    if args.sweep:
        print("Iniciando Barrido de Arquitecturas (Sweep)...")
        run_arch_sweep(DEVICE, base_blocks=2, deltas=(-2, 0, +2), head_set=(2, 4, 6), sweep_fold=1)
    else:
        print(f"Iniciando Evaluación 5-Fold para Arquitectura nb{args.n_blocks}_h{args.n_heads}...")
        run_full_5fold_for_config(DEVICE, n_blocks=args.n_blocks, n_heads=args.n_heads)

if __name__ == "__main__":
    main()
