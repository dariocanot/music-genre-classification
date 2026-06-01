#!/usr/bin/env python3
"""
diagnose_dataset.py  --  Analizar desbalance de clases y problemas de datos

USAGE:
    python diagnose_dataset.py --data_dir ./data
    python diagnose_dataset.py --data_dir ./data --verbose
"""

import os
import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt


def analyze_split(data_dir, split_name):
    """Analizar una split específica (training, validation, test)."""
    npz_path = os.path.join(data_dir, f"fma_mel_training.npz")
    
    if not os.path.exists(npz_path):
        print(f"⚠️  No encontrado: {npz_path}")
        return None
    
    print(f"\n{'='*80}")
    print(f"📊 ANÁLISIS: {split_name.upper()}")
    print(f"{'='*80}")
    
    data = np.load(npz_path, allow_pickle=True)
    
    X = data['mfcc']
    y = data['labels']
    raw_mapping = data['mapping']
    if hasattr(raw_mapping, 'ndim') and raw_mapping.ndim == 0:
        mapping = raw_mapping.item()
    else:
        mapping = raw_mapping
    if not isinstance(mapping, dict):
        mapping = {i: name for i, name in enumerate(mapping)}
    
    print(f"\n📈 Dimensiones:")
    print(f"  - X shape: {X.shape}  (muestras, frames, mel_bands)")
    print(f"  - y shape: {y.shape}  (labels)")
    print(f"  - Clases: {len(mapping)}")
    
    # Distribución de clases
    print(f"\n📋 Distribución de Clases:")
    print(f"{'ID':<5} {'Género':<20} {'Conteo':<10} {'%':<8} {'Ratio':<12} {'Crítico?':<10}")
    print("-" * 80)
    
    unique, counts = np.unique(y, return_counts=True)
    class_dist = dict(zip(unique, counts))
    
    total = len(y)
    min_count = min(counts)
    max_count = max(counts)
    max_ratio = max_count / min_count
    
    problem_classes = []
    for class_id, count in zip(unique, counts):
        percentage = (count / total) * 100
        ratio = count / min_count
        genre_name = mapping.get(class_id, f"Unknown {class_id}")
        
        critical = ""
        if percentage < 5:
            critical = "🔴 CRÍTICO"
            problem_classes.append((class_id, genre_name, count, ratio))
        elif percentage < 10:
            critical = "🟠 GRAVE"
        elif ratio > 5:
            critical = "🟡 ALERTA"
        
        print(f"{class_id:<5} {genre_name:<20} {count:<10} {percentage:<7.1f}% {ratio:<11.2f}x {critical:<10}")
    
    print(f"\n📊 Estadísticas Globales:")
    print(f"  - Total muestras: {total}")
    print(f"  - Clase mayor: {max_count} ({(max_count/total)*100:.1f}%)")
    print(f"  - Clase menor: {min_count} ({(min_count/total)*100:.1f}%)")
    print(f"  - Ratio desbalance: {max_ratio:.2f}x")
    
    if max_ratio > 10:
        print(f"  ⚠️  DESBALANCE SEVERO (>10x) - Necesita Focal Loss + WeightedSampler")
    elif max_ratio > 5:
        print(f"  ⚠️  DESBALANCE MODERADO (5-10x) - Necesita técnicas de rebalancing")
    else:
        print(f"  ✓ Desbalance manejable (<5x)")
    
    # Análisis de varianza en muestras
    print(f"\n📐 Estadísticas de Características (X):")
    X_flat = X.reshape(X.shape[0], -1)
    print(f"  - Mean global: {X_flat.mean():.4f}")
    print(f"  - Std global:  {X_flat.std():.4f}")
    print(f"  - Min: {X_flat.min():.4f}")
    print(f"  - Max: {X_flat.max():.4f}")
    
    # Per-class variance
    print(f"\n🔍 Varianza POR CLASE (puede explicar aprendizaje débil):")
    print(f"{'ID':<5} {'Género':<20} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-" * 80)
    
    for class_id in unique:
        mask = y == class_id
        X_class = X[mask].reshape(mask.sum(), -1)
        genre_name = mapping.get(class_id, f"Unknown {class_id}")
        
        print(f"{class_id:<5} {genre_name:<20} {X_class.mean():<10.4f} {X_class.std():<10.4f} "
              f"{X_class.min():<10.4f} {X_class.max():<10.4f}")
    
    return {
        'split': split_name,
        'n_samples': total,
        'n_classes': len(mapping),
        'class_counts': class_dist,
        'max_ratio': max_ratio,
        'problem_classes': problem_classes,
        'mapping': mapping,
    }


def compare_splits(results):
    """Comparar distribución entre training, validation, test."""
    
    if not results:
        return
    
    print(f"\n{'='*80}")
    print("📊 COMPARACIÓN ENTRE SPLITS")
    print(f"{'='*80}")
    
    print(f"\n{'Split':<15} {'N Muestras':<15} {'Ratio Desbalance':<20}")
    print("-" * 80)
    
    for r in results:
        split = r['split']
        n_samples = r['n_samples']
        max_ratio = r['max_ratio']
        
        print(f"{split:<15} {n_samples:<15} {max_ratio:<19.2f}x")
    
    # Verificar si training y validation tienen distribuciones similares
    if len(results) >= 2:
        train_dist = results[0]['class_counts']
        val_dist = results[1]['class_counts']
        
        print(f"\n⚠️  VERIFICACIÓN: ¿Training y Validation tienen distribuciones similares?")
        
        total_train = sum(train_dist.values())
        total_val = sum(val_dist.values())
        
        diffs = []
        for class_id in train_dist.keys():
            train_pct = (train_dist.get(class_id, 0) / total_train) * 100
            val_pct = (val_dist.get(class_id, 0) / total_val) * 100
            diff = abs(train_pct - val_pct)
            diffs.append(diff)
            
            if diff > 5:
                print(f"  🔴 Clase {class_id}: Train {train_pct:.1f}% vs Val {val_pct:.1f}% (Δ={diff:.1f}%)")
        
        if max(diffs) <= 5:
            print(f"  ✓ Distribuciones similares")
        else:
            print(f"  ⚠️  PROBLEMA: Distribuciones muy diferentes")
            print(f"     → Considera usar StratifiedKFold para splits")


def generate_recommendations(results):
    """Generar recomendaciones basadas en análisis."""
    
    if not results:
        return
    
    train_result = results[0]  # Asumiendo que el primero es training
    
    print(f"\n{'='*80}")
    print("💡 RECOMENDACIONES")
    print(f"{'='*80}\n")
    
    max_ratio = train_result['max_ratio']
    problem_classes = train_result['problem_classes']
    
    # Recomendación 1: Focal Loss
    if max_ratio > 8:
        print("1️⃣  USAR FOCAL LOSS (con gamma=2.0 o superior)")
        print(f"   Razón: Desbalance severo ({max_ratio:.2f}x)")
        print(f"   Comando: python train.py --use_focal_loss --focal_gamma 2.0\n")
    else:
        print("1️⃣  Weighted CrossEntropy PUEDE funcionar")
        print(f"   Razón: Desbalance moderado ({max_ratio:.2f}x)")
        print(f"   PERO: Probar Focal Loss igual para mejor performance\n")
    
    # Recomendación 2: WeightedRandomSampler
    print("2️⃣  USAR WeightedRandomSampler (re-muestreo estratificado)")
    print(f"   Beneficio: +3-5% en clases minoritarias")
    print(f"   Comando: python train.py --use_weighted_sampler\n")
    
    # Recomendación 3: Arquitectura
    if max_ratio > 15 or len(problem_classes) > 2:
        print("3️⃣  USAR ResNetCNN (arquitectura profunda)")
        print(f"   Razón: Desbalance EXTREMO ({max_ratio:.2f}x)")
        print(f"   Beneficio: Mejor gradientes + más parámetros")
        print(f"   Comando: python train.py --model_type resnet\n")
    else:
        print("3️⃣  USAR ImprovedCNN (arquitectura equilibrada)")
        print(f"   Razón: Desbalance {max_ratio:.2f}x")
        print(f"   Beneficio: Mejor que SimpleCNN, menos overhead que ResNet")
        print(f"   Comando: python train.py --model_type improved\n")
    
    # Recomendación 4: Data augmentation
    print("4️⃣  USAR AdvancedAugment (augmentación sofisticada)")
    print(f"   Técnicas: Time shift + Freq shift + SpecAugment masking")
    print(f"   Comando: python train.py --augment (ya activada por defecto)\n")
    
    # Recomendación 5: Clases específicas
    if problem_classes:
        print("5️⃣  CLASES CON PROBLEMAS CRÍTICOS:")
        for class_id, genre_name, count, ratio in problem_classes:
            print(f"   - Clase {class_id} ({genre_name}): {count} muestras ({ratio:.2f}x menor)")
        print("\n   OPCIONES:")
        print("   a) Aumentar gamma de Focal Loss a 3.0-4.0")
        print("   b) Considerar SMOTE oversampling para estas clases")
        print("   c) Limpiar datos ruidosos manualmente")
        print("   d) Obtener más muestras de estos géneros\n")
    
    # Recomendación 6: Hyperparameters
    print("6️⃣  HYPERPARAMETERS SUGERIDOS:")
    print(f"   - Dropout: 0.4-0.5 (para evitar overfitting)")
    print(f"   - Learning rate: 5e-4 a 1e-3")
    print(f"   - Batch size: 32 (nunca < 16 con WeightedSampler)")
    print(f"   - Epochs: 100-150 (temprano con ReduceLROnPlateau)")
    print(f"   - Weight decay: 1e-4\n")
    
    # Recomendación 7: Métrica de checkpoint
    print("7️⃣  CHECKPOINTING:")
    print(f"   - USAR: F1 Macro (penaliza si cualquier clase falla)")
    print(f"   - NO USAR: Accuracy (ignora clases minoritarias)")
    print(f"   - Implementado en train_improved.py\n")


def main():
    parser = argparse.ArgumentParser(
        description="Diagnosticar problemas en dataset de géneros musicales"
    )
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Path a datos preprocesados")
    parser.add_argument("--verbose", action="store_true",
                        help="Mostrar información detallada")
    parser.add_argument("--splits", type=str, default="training,validation,test",
                        help="Splits a analizar (comma-separated)")
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.data_dir):
        print(f"❌ Directorio no encontrado: {args.data_dir}")
        print(f"   Crea tus datos preprocesados en: {os.path.abspath(args.data_dir)}")
        return
    
    splits_to_analyze = [s.strip() for s in args.splits.split(",")]
    
    print(f"\n{'='*80}")
    print("🔍 DIAGNÓSTICO DE DATASET - FMA MUSIC GENRE CLASSIFICATION")
    print(f"{'='*80}")
    
    results = []
    for split_name in splits_to_analyze:
        result = analyze_split(args.data_dir, split_name)
        if result:
            results.append(result)
    
    if results:
        compare_splits(results)
        generate_recommendations(results)
        
        print(f"\n{'='*80}")
        print("✅ DIAGNÓSTICO COMPLETADO")
        print(f"{'='*80}\n")
    else:
        print("\n❌ No se pudieron analizar los datos")


if __name__ == "__main__":
    main()
