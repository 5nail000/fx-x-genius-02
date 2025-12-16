"""Оптимизация порога для бинарных и мультиклассовых моделей."""

import pandas as pd
import numpy as np
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    precision_recall_curve, auc, roc_curve, roc_auc_score,
    confusion_matrix
)
import xgboost as xgb

logger = logging.getLogger(__name__)


class ThresholdOptimizer:
    """Класс для оптимизации порога классификации."""
    
    def __init__(self, model_type: str = 'binary'):
        """
        Инициализирует оптимизатор порога.
        
        Args:
            model_type: Тип модели ('binary' или 'multiclass')
        """
        self.model_type = model_type
    
    def optimize_binary_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        min_recall: float = 0.7,
        min_precision: float = 0.5,
        target_signal_rate: Optional[float] = None,
        signal_rate_tolerance: float = 0.1
    ) -> Dict[str, Any]:
        """
        Оптимизирует порог для бинарной классификации (Stage 1).
        
        Приоритеты:
        1. Recall-first (не пропустить движение)
        2. Precision (не засорять Stage 2)
        3. Signal rate (контроль частоты)
        4. PR-AUC (стабильность)
        
        Args:
            y_true: Истинные метки (0 = silence, 1 = signal)
            y_proba: Вероятности класса 1 (signal)
            min_recall: Минимальный требуемый recall
            min_precision: Минимальный требуемый precision
            target_signal_rate: Целевая доля сигналов (опционально)
            signal_rate_tolerance: Допустимое отклонение от целевой доли сигналов
        
        Returns:
            Словарь с результатами оптимизации
        """
        logger.info("=" * 60)
        logger.info("Binary Threshold Optimization (Stage 1)")
        logger.info("=" * 60)
        
        # Вычисляем PR-AUC
        precision_vals, recall_vals, pr_thresholds = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall_vals, precision_vals)
        
        logger.info(f"PR-AUC: {pr_auc:.4f}")
        
        # Перебираем пороги
        thresholds = np.arange(0.05, 0.95, 0.01)
        results = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            # Signal rate (доля сигналов)
            signal_rate = y_pred.mean()
            total_signals = y_pred.sum()
            
            # Проверяем ограничения
            meets_recall = recall >= min_recall
            meets_precision = precision >= min_precision
            
            # Проверяем target_signal_rate, если указан
            meets_signal_rate = True
            if target_signal_rate is not None:
                meets_signal_rate = abs(signal_rate - target_signal_rate) <= signal_rate_tolerance
            
            # Композитная метрика (приоритет: recall > precision > signal_rate)
            # Используем взвешенную сумму с приоритетом recall
            composite_score = (
                0.4 * recall +  # Приоритет recall (не пропустить движение)
                0.3 * precision +  # Precision (не засорять Stage 2)
                0.2 * f1 +  # F1 как баланс
                0.1 * (1.0 - abs(signal_rate - (target_signal_rate or 0.3)))  # Близость к целевому signal rate
            )
            
            # Штраф за невыполнение ограничений
            if not meets_recall:
                composite_score *= 0.5  # Сильный штраф
            if not meets_precision:
                composite_score *= 0.8  # Умеренный штраф
            if not meets_signal_rate and target_signal_rate is not None:
                composite_score *= 0.9  # Небольшой штраф
            
            results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'signal_rate': signal_rate,
                'total_signals': total_signals,
                'composite_score': composite_score,
                'meets_recall': meets_recall,
                'meets_precision': meets_precision,
                'meets_signal_rate': meets_signal_rate
            })
        
        results_df = pd.DataFrame(results)
        
        # Фильтруем результаты, которые удовлетворяют всем ограничениям
        valid_results = results_df[
            results_df['meets_recall'] & 
            results_df['meets_precision'] &
            (results_df['meets_signal_rate'] if target_signal_rate is not None else True)
        ]
        
        if len(valid_results) > 0:
            # Выбираем лучший по composite_score
            best = valid_results.loc[valid_results['composite_score'].idxmax()]
            logger.info(f"\nFound {len(valid_results)} valid thresholds")
        else:
            # Если нет валидных, выбираем лучший по recall (приоритет)
            logger.warning("No thresholds meet all constraints. Selecting best by recall.")
            best = results_df.loc[results_df['recall'].idxmax()]
        
        optimal_threshold = best['threshold']
        
        logger.info(f"\nOptimal Threshold: {optimal_threshold:.4f}")
        logger.info(f"  Precision: {best['precision']:.4f}")
        logger.info(f"  Recall: {best['recall']:.4f}")
        logger.info(f"  F1: {best['f1']:.4f}")
        logger.info(f"  Signal Rate: {best['signal_rate']:.2%}")
        logger.info(f"  Total Signals: {int(best['total_signals'])}")
        logger.info(f"  Composite Score: {best['composite_score']:.4f}")
        
        return {
            'optimal_threshold': float(optimal_threshold),
            'precision': float(best['precision']),
            'recall': float(best['recall']),
            'f1': float(best['f1']),
            'signal_rate': float(best['signal_rate']),
            'total_signals': int(best['total_signals']),
            'pr_auc': float(pr_auc),
            'all_results': results_df.to_dict('records'),
            'meets_constraints': {
                'recall': bool(best['meets_recall']),
                'precision': bool(best['meets_precision']),
                'signal_rate': bool(best['meets_signal_rate']) if target_signal_rate is not None else None
            }
        }
    
    def optimize_multiclass_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        class_names: Optional[List[str]] = None,
        metric: str = 'f1'
    ) -> Dict[str, Any]:
        """
        Оптимизирует пороги для мультиклассовой классификации (Stage 2).
        
        Args:
            y_true: Истинные метки
            y_proba: Матрица вероятностей (n_samples, n_classes)
            class_names: Названия классов
            metric: Метрика для оптимизации ('f1', 'precision', 'recall')
        
        Returns:
            Словарь с результатами оптимизации
        """
        logger.info("=" * 60)
        logger.info("Multiclass Threshold Optimization (Stage 2)")
        logger.info("=" * 60)
        
        n_classes = y_proba.shape[1]
        if class_names is None:
            class_names = [f'class_{i}' for i in range(n_classes)]
        
        optimal_thresholds = {}
        results = {}
        
        # Оптимизируем порог для каждого класса отдельно
        for class_idx in range(n_classes):
            class_name = class_names[class_idx] if class_idx < len(class_names) else f'class_{class_idx}'
            
            # Бинаризуем: интересующий класс vs остальные
            y_binary = (y_true == class_idx).astype(int)
            y_proba_binary = y_proba[:, class_idx]
            
            # Перебираем пороги
            thresholds = np.arange(0.1, 0.95, 0.01)
            best_threshold = 0.5
            best_score = 0
            
            for threshold in thresholds:
                y_pred_binary = (y_proba_binary >= threshold).astype(int)
                
                if metric == 'f1':
                    score = f1_score(y_binary, y_pred_binary, zero_division=0)
                elif metric == 'precision':
                    score = precision_score(y_binary, y_pred_binary, zero_division=0)
                elif metric == 'recall':
                    score = recall_score(y_binary, y_pred_binary, zero_division=0)
                else:
                    score = f1_score(y_binary, y_pred_binary, zero_division=0)
                
                if score > best_score:
                    best_score = score
                    best_threshold = threshold
            
            optimal_thresholds[class_name] = float(best_threshold)
            results[class_name] = {
                'optimal_threshold': float(best_threshold),
                'best_score': float(best_score)
            }
            
            logger.info(f"{class_name}: Optimal threshold = {best_threshold:.4f}, {metric.upper()} = {best_score:.4f}")
        
        # Общий порог (среднее)
        general_threshold = np.mean(list(optimal_thresholds.values()))
        optimal_thresholds['general'] = float(general_threshold)
        
        logger.info(f"\nGeneral threshold (average): {general_threshold:.4f}")
        
        return {
            'optimal_thresholds': optimal_thresholds,
            'class_results': results,
            'general_threshold': float(general_threshold)
        }
    
    def plot_binary_optimization(
        self,
        optimization_result: Dict[str, Any],
        output_path: Union[str, Path]
    ):
        """
        Визуализирует результаты оптимизации для бинарной модели.
        
        Args:
            optimization_result: Результат optimize_binary_threshold
            output_path: Путь для сохранения графика
        """
        results_df = pd.DataFrame(optimization_result['all_results'])
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Precision-Recall по порогам
        axes[0, 0].plot(results_df['threshold'], results_df['precision'], label='Precision', linewidth=2)
        axes[0, 0].plot(results_df['threshold'], results_df['recall'], label='Recall', linewidth=2)
        axes[0, 0].axvline(x=optimization_result['optimal_threshold'], color='r', 
                          linestyle='--', label=f'Optimal: {optimization_result["optimal_threshold"]:.3f}')
        axes[0, 0].set_xlabel('Threshold')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_title('Precision & Recall vs Threshold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. F1 по порогам
        axes[0, 1].plot(results_df['threshold'], results_df['f1'], label='F1', linewidth=2, color='green')
        axes[0, 1].axvline(x=optimization_result['optimal_threshold'], color='r', 
                          linestyle='--', label=f'Optimal: {optimization_result["optimal_threshold"]:.3f}')
        axes[0, 1].set_xlabel('Threshold')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].set_title('F1 Score vs Threshold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Signal Rate по порогам
        axes[1, 0].plot(results_df['threshold'], results_df['signal_rate'], label='Signal Rate', linewidth=2, color='orange')
        axes[1, 0].axvline(x=optimization_result['optimal_threshold'], color='r', 
                          linestyle='--', label=f'Optimal: {optimization_result["optimal_threshold"]:.3f}')
        axes[1, 0].set_xlabel('Threshold')
        axes[1, 0].set_ylabel('Signal Rate')
        axes[1, 0].set_title('Signal Rate vs Threshold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Composite Score по порогам
        axes[1, 1].plot(results_df['threshold'], results_df['composite_score'], label='Composite Score', linewidth=2, color='purple')
        axes[1, 1].axvline(x=optimization_result['optimal_threshold'], color='r', 
                          linestyle='--', label=f'Optimal: {optimization_result["optimal_threshold"]:.3f}')
        axes[1, 1].set_xlabel('Threshold')
        axes[1, 1].set_ylabel('Composite Score')
        axes[1, 1].set_title('Composite Score vs Threshold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Binary threshold optimization plot saved to: {output_path}")
    
    def create_optimization_report(
        self,
        model: xgb.XGBClassifier,
        X_val: Union[pd.DataFrame, np.ndarray],
        y_val: Union[pd.Series, np.ndarray],
        model_type: str = 'binary',
        output_dir: Union[str, Path] = 'threshold_optimization',
        **optimization_kwargs
    ) -> Dict[str, Any]:
        """
        Создает полный отчет об оптимизации порога.
        
        Args:
            model: Обученная модель
            X_val: Валидационные признаки
            y_val: Валидационные метки
            model_type: Тип модели ('binary' или 'multiclass')
            output_dir: Директория для сохранения отчетов
            **optimization_kwargs: Дополнительные параметры для оптимизации
        
        Returns:
            Словарь с результатами оптимизации
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Получаем вероятности
        y_proba = model.predict_proba(X_val)
        y_val_array = np.array(y_val)
        
        if model_type == 'binary':
            # Для бинарной модели берем вероятности класса 1
            y_proba_binary = y_proba[:, 1]
            
            # Оптимизируем порог
            result = self.optimize_binary_threshold(y_val_array, y_proba_binary, **optimization_kwargs)
            
            # Визуализация
            plot_path = output_dir / 'binary_threshold_optimization.png'
            self.plot_binary_optimization(result, plot_path)
            
            # Сохраняем отчет
            report_path = output_dir / 'binary_threshold_report.json'
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"\nBinary threshold optimization report saved to: {report_path}")
            
            return result
        
        else:
            # Для мультиклассовой модели
            class_names = optimization_kwargs.get('class_names', None)
            metric = optimization_kwargs.get('metric', 'f1')
            
            result = self.optimize_multiclass_threshold(
                y_val_array, y_proba, class_names=class_names, metric=metric
            )
            
            # Сохраняем отчет
            report_path = output_dir / 'multiclass_threshold_report.json'
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"\nMulticlass threshold optimization report saved to: {report_path}")
            
            return result

