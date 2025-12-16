"""Мониторинг переобучения для бинарных и мультиклассовых моделей."""

import pandas as pd
import numpy as np
import logging
import matplotlib
matplotlib.use('Agg')  # Используем non-interactive backend
import matplotlib.pyplot as plt
import joblib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_curve, auc, precision_recall_curve, roc_auc_score,
    classification_report, confusion_matrix
)
import xgboost as xgb

logger = logging.getLogger(__name__)


class OverfittingMonitor:
    """Класс для мониторинга переобучения бинарных и мультиклассовых моделей."""
    
    def __init__(self, threshold: float = 0.1, model_type: str = 'auto'):
        """
        Инициализирует монитор переобучения.
        
        Args:
            threshold: Порог для определения переобучения (gap между train и val)
            model_type: Тип модели ('binary', 'multiclass', 'auto' - определяется автоматически)
        """
        self.threshold = threshold
        self.model_type = model_type
        self.alerts = []
    
    def _detect_model_type(self, model: xgb.XGBClassifier) -> str:
        """Определяет тип модели по её параметрам."""
        if self.model_type != 'auto':
            return self.model_type
        
        objective = getattr(model, 'objective', None)
        if objective is None:
            # Пробуем получить из параметров модели
            if hasattr(model, 'get_params'):
                params = model.get_params()
                objective = params.get('objective', '')
        
        if 'binary' in str(objective).lower():
            return 'binary'
        elif 'multi' in str(objective).lower():
            return 'multiclass'
        else:
            # Пробуем определить по количеству классов
            if hasattr(model, 'n_classes_'):
                return 'binary' if model.n_classes_ == 2 else 'multiclass'
            return 'binary'  # По умолчанию
    
    def compare_metrics(
        self,
        train_metrics: Dict[str, Any],
        val_metrics: Dict[str, Any],
        test_metrics: Optional[Dict[str, Any]] = None,
        model_type: Optional[str] = None
    ) -> List[str]:
        """
        Сравнивает метрики на train/validation/test.
        
        Args:
            train_metrics: Метрики на обучающей выборке
            val_metrics: Метрики на валидационной выборке
            test_metrics: Метрики на тестовой выборке (опционально)
            model_type: Тип модели ('binary' или 'multiclass')
        
        Returns:
            Список предупреждений о переобучении
        """
        logger.info("=" * 60)
        logger.info("Overfitting Analysis")
        logger.info("=" * 60)
        
        self.alerts = []
        
        # Маппинг ключей метрик (поддерживаем разные форматы)
        metric_mapping = {
            'f1_score': ['f1_score', 'f1_macro', 'f1-score', 'f1'],
            'precision': ['precision', 'precision_macro'],
            'recall': ['recall', 'recall_macro'],
            'accuracy': ['accuracy', 'acc']
        }
        
        def get_metric_value(metrics_dict: Dict[str, Any], metric_name: str) -> float:
            """Извлекает значение метрики с учетом разных форматов."""
            if not metrics_dict:
                return 0.0
            
            # Пробуем разные варианты ключей
            for key_variant in metric_mapping.get(metric_name, [metric_name]):
                if key_variant in metrics_dict:
                    return float(metrics_dict[key_variant])
            
            # Если не найдено напрямую, пробуем из classification_report
            if 'classification_report' in metrics_dict:
                cr = metrics_dict['classification_report']
                if isinstance(cr, dict):
                    if metric_name == 'f1_score' and 'macro avg' in cr:
                        return float(cr['macro avg'].get('f1-score', 0))
                    elif metric_name == 'precision' and 'macro avg' in cr:
                        return float(cr['macro avg'].get('precision', 0))
                    elif metric_name == 'recall' and 'macro avg' in cr:
                        return float(cr['macro avg'].get('recall', 0))
                    elif metric_name == 'accuracy' and 'accuracy' in cr:
                        return float(cr['accuracy'])
            
            return 0.0
        
        # Определяем метрики для проверки
        if model_type == 'binary':
            metrics_to_check = ['f1_score', 'precision', 'recall', 'accuracy']
        else:
            # Для мультиклассовой модели используем weighted/macro метрики
            metrics_to_check = ['f1_score', 'precision', 'recall', 'accuracy']
            # Пробуем найти weighted версии
            if 'f1_score_weighted' in train_metrics or 'f1_score_weighted' in val_metrics:
                metrics_to_check = ['f1_score_weighted', 'f1_score_macro'] + metrics_to_check
        
        for metric in metrics_to_check:
            train_val = get_metric_value(train_metrics, metric)
            val_val = get_metric_value(val_metrics, metric)
            gap = train_val - val_val
            
            logger.info(f"\n{metric.upper()}:")
            logger.info(f"  Train: {train_val:.4f}")
            logger.info(f"  Validation: {val_val:.4f}")
            logger.info(f"  Gap: {gap:.4f}")
            
            if gap > self.threshold:
                alert = f"WARNING: {metric} gap ({gap:.4f}) exceeds threshold ({self.threshold})"
                logger.warning(alert)
                self.alerts.append(alert)
            else:
                logger.info(f"  OK: Gap is within acceptable range")
            
            if test_metrics:
                test_val = get_metric_value(test_metrics, metric)
                logger.info(f"  Test: {test_val:.4f}")
                test_gap = val_val - test_val
                logger.info(f"  Val-Test Gap: {test_gap:.4f}")
        
        return self.alerts
    
    def plot_learning_curves(
        self,
        train_scores: List[float],
        val_scores: List[float],
        output_path: Union[str, Path] = 'learning_curves.png',
        metric_name: str = 'Score'
    ):
        """
        Визуализирует learning curves.
        
        Args:
            train_scores: Список метрик на обучающей выборке по эпохам
            val_scores: Список метрик на валидационной выборке по эпохам
            output_path: Путь для сохранения графика
            metric_name: Название метрики для подписи оси Y
        """
        if not train_scores or not val_scores:
            logger.warning("No learning curve data available")
            return
        
        plt.figure(figsize=(12, 6))
        
        epochs = range(1, len(train_scores) + 1)
        plt.plot(epochs, train_scores, 'b-', label='Train Score', linewidth=2)
        plt.plot(epochs, val_scores, 'r-', label='Validation Score', linewidth=2)
        
        plt.xlabel('Epoch / Iteration')
        plt.ylabel(metric_name)
        plt.title('Learning Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Добавляем зону переобучения
        if len(train_scores) > 0 and len(val_scores) > 0:
            gaps = np.array(train_scores) - np.array(val_scores)
            max_gap_idx = np.argmax(gaps)
            if max_gap_idx < len(epochs):
                plt.axvline(x=epochs[max_gap_idx], color='orange', linestyle='--',
                           label='Max Gap', alpha=0.7)
        
        plt.tight_layout()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Learning curves saved to: {output_path}")
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        output_path: Union[str, Path] = 'roc_curve.png'
    ):
        """
        Строит ROC кривую для бинарной модели.
        
        Args:
            y_true: Истинные метки
            y_proba: Вероятности положительного класса
            output_path: Путь для сохранения графика
        """
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve (Binary Classification)')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"ROC curve saved to: {output_path} (AUC = {roc_auc:.4f})")
        return roc_auc
    
    def plot_pr_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        output_path: Union[str, Path] = 'pr_curve.png'
    ):
        """
        Строит Precision-Recall кривую для бинарной модели.
        
        Args:
            y_true: Истинные метки
            y_proba: Вероятности положительного класса
            output_path: Путь для сохранения графика
        """
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve (Binary Classification)')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Precision-Recall curve saved to: {output_path} (AUC = {pr_auc:.4f})")
        return pr_auc
    
    def analyze_feature_importance(
        self,
        model: xgb.XGBClassifier,
        feature_names: List[str],
        output_path: Optional[Union[str, Path]] = None,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Анализирует важность фичей для бинарной или мультиклассовой модели.
        
        Args:
            model: Обученная модель
            feature_names: Список названий фичей
            output_path: Путь для сохранения CSV (опционально)
            top_n: Количество топ фичей для вывода
        
        Returns:
            DataFrame с важностью фичей
        """
        try:
            # Получаем базовую модель (если калиброванная)
            base_model = model
            if hasattr(model, 'estimator'):
                base_model = model.estimator
            
            # Получаем важность фичей
            importance = base_model.feature_importances_
            
            # Создаем DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(importance)],
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            logger.info(f"\nTop {top_n} features by importance:")
            logger.info(importance_df.head(top_n).to_string())
            
            if output_path:
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                importance_df.to_csv(output_path, index=False)
                logger.info(f"Feature importance saved to: {output_path}")
            
            return importance_df
            
        except Exception as e:
            logger.warning(f"Error analyzing feature importance: {str(e)}")
            return pd.DataFrame()
    
    def analyze_shap_values(
        self,
        model: xgb.XGBClassifier,
        X_sample: Union[pd.DataFrame, np.ndarray],
        feature_names: List[str],
        model_type: str = 'binary',
        classes_to_analyze: Optional[List[int]] = None,
        top_n: int = 20,
        sample_size: int = 1000
    ) -> Optional[Dict[str, Any]]:
        """
        Анализирует SHAP значения.
        
        Args:
            model: Обученная модель
            X_sample: Выборка данных для анализа
            feature_names: Список названий фичей
            model_type: Тип модели ('binary' или 'multiclass')
            classes_to_analyze: Список классов для анализа (для multiclass)
            top_n: Количество топ фичей для вывода
            sample_size: Размер выборки для SHAP анализа
        
        Returns:
            Словарь с результатами SHAP анализа
        """
        try:
            import shap
        except ImportError:
            logger.warning("SHAP not installed. Install with: pip install shap")
            return None
        
        try:
            logger.info("Computing SHAP values...")
            
            # Получаем базовую модель
            base_model = model
            if hasattr(model, 'estimator'):
                base_model = model.estimator
            
            # Используем TreeExplainer для XGBoost
            explainer = shap.TreeExplainer(base_model)
            
            # Подготавливаем выборку
            if isinstance(X_sample, pd.DataFrame):
                X_sample_shap = X_sample.sample(n=min(sample_size, len(X_sample)), random_state=42) if len(X_sample) > sample_size else X_sample
                X_sample_shap = X_sample_shap.values
            else:
                indices = np.random.choice(len(X_sample), size=min(sample_size, len(X_sample)), replace=False)
                X_sample_shap = X_sample[indices]
            
            shap_values = explainer.shap_values(X_sample_shap)
            
            results = {}
            
            if model_type == 'binary':
                # Для бинарной модели shap_values может быть одним массивом или списком из 2
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # Берем для положительного класса
                
                # Вычисляем среднее абсолютное значение SHAP
                shap_magnitude = np.abs(shap_values).mean(axis=0)
                
                shap_df = pd.DataFrame({
                    'feature': feature_names[:len(shap_magnitude)],
                    'shap_magnitude': shap_magnitude,
                    'shap_mean': shap_values.mean(axis=0),
                    'shap_std': shap_values.std(axis=0)
                }).sort_values('shap_magnitude', ascending=False)
                
                logger.info(f"\nTop {top_n} features by SHAP magnitude (binary):")
                logger.info(shap_df.head(top_n).to_string())
                
                results['binary'] = {
                    'shap_df': shap_df,
                    'shap_values': shap_values,
                    'max_magnitude': shap_magnitude.max()
                }
                
            else:
                # Для мультиклассовой модели
                if not isinstance(shap_values, list):
                    shap_values = [shap_values]
                
                if classes_to_analyze is None:
                    classes_to_analyze = list(range(len(shap_values)))
                
                for class_id in classes_to_analyze:
                    if class_id < len(shap_values):
                        class_shap = shap_values[class_id]
                        shap_magnitude = np.abs(class_shap).mean(axis=0)
                        
                        shap_df = pd.DataFrame({
                            'feature': feature_names[:len(shap_magnitude)],
                            'shap_magnitude': shap_magnitude,
                            'shap_mean': class_shap.mean(axis=0),
                            'shap_std': class_shap.std(axis=0)
                        }).sort_values('shap_magnitude', ascending=False)
                        
                        logger.info(f"\nTop {top_n} features by SHAP magnitude for class {class_id}:")
                        logger.info(shap_df.head(top_n).to_string())
                        
                        results[class_id] = {
                            'shap_df': shap_df,
                            'shap_values': class_shap,
                            'max_magnitude': shap_magnitude.max(),
                            'top_features': shap_df.head(top_n)['feature'].tolist()
                        }
            
            return results
            
        except Exception as e:
            logger.warning(f"Error computing SHAP values: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def create_overfitting_report(
        self,
        model: xgb.XGBClassifier,
        train_metrics: Dict[str, Any],
        val_metrics: Dict[str, Any],
        test_metrics: Optional[Dict[str, Any]] = None,
        X_train: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_train: Optional[Union[pd.Series, np.ndarray]] = None,
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
        output_dir: Union[str, Path] = 'overfitting_reports',
        include_shap: bool = False,
        rare_classes: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Создает полный отчет о переобучении.
        
        Args:
            model: Обученная модель
            train_metrics: Метрики на обучающей выборке
            val_metrics: Метрики на валидационной выборке
            test_metrics: Метрики на тестовой выборке (опционально)
            X_train: Обучающие данные (для SHAP и кривых)
            y_train: Обучающие метки (для кривых)
            X_val: Валидационные данные (для SHAP)
            y_val: Валидационные метки (для кривых)
            feature_names: Список названий фичей
            output_dir: Директория для сохранения отчетов
            include_shap: Включать ли SHAP анализ (может быть медленным)
        
        Returns:
            Словарь с отчетом
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Определяем тип модели
        model_type = self._detect_model_type(model)
        logger.info(f"Detected model type: {model_type}")
        
        # Сравниваем метрики
        alerts = self.compare_metrics(train_metrics, val_metrics, test_metrics, model_type)
        
        # Получаем названия фичей
        if feature_names is None:
            if hasattr(model, 'feature_names_in_'):
                feature_names = list(model.feature_names_in_)
            elif X_train is not None and isinstance(X_train, pd.DataFrame):
                feature_names = list(X_train.columns)
            else:
                feature_names = [f'feature_{i}' for i in range(model.n_features_in_)]
        
        report = {
            'timestamp': timestamp,
            'model_type': model_type,
            'threshold': self.threshold,
            'train_metrics': train_metrics,
            'validation_metrics': val_metrics,
            'test_metrics': test_metrics if test_metrics else None,
            'alerts': alerts,
            'overfitting_detected': len(alerts) > 0
        }
        
        # Анализ важности фичей
        logger.info("\n" + "=" * 60)
        logger.info("Feature Importance Analysis")
        logger.info("=" * 60)
        importance_df = self.analyze_feature_importance(
            model, feature_names,
            output_path=output_dir / f'feature_importance_{timestamp}.csv'
        )
        report['feature_importance'] = importance_df.to_dict('records') if not importance_df.empty else None
        
        # Для бинарной модели: ROC и PR кривые
        if model_type == 'binary' and X_val is not None and y_val is not None:
            logger.info("\n" + "=" * 60)
            logger.info("Binary Classification Curves")
            logger.info("=" * 60)
            
            try:
                y_proba = model.predict_proba(X_val)[:, 1]
                roc_auc = self.plot_roc_curve(
                    np.array(y_val),
                    y_proba,
                    output_path=output_dir / f'roc_curve_{timestamp}.png'
                )
                pr_auc = self.plot_pr_curve(
                    np.array(y_val),
                    y_proba,
                    output_path=output_dir / f'pr_curve_{timestamp}.png'
                )
                report['roc_auc'] = roc_auc
                report['pr_auc'] = pr_auc
            except Exception as e:
                logger.warning(f"Error creating binary curves: {str(e)}")
        
        # SHAP анализ (опционально)
        if include_shap and X_val is not None:
            logger.info("\n" + "=" * 60)
            logger.info("SHAP Analysis")
            logger.info("=" * 60)
            
            classes_to_analyze = None
            if model_type == 'multiclass':
                # Используем переданные rare_classes или анализируем все классы
                if rare_classes is not None:
                    classes_to_analyze = rare_classes
                elif hasattr(model, 'classes_'):
                    classes_to_analyze = list(model.classes_)
                else:
                    classes_to_analyze = list(range(model.n_classes_))
            
            shap_results = self.analyze_shap_values(
                model, X_val, feature_names,
                model_type=model_type,
                classes_to_analyze=classes_to_analyze
            )
            report['shap_analysis'] = shap_results
            
            # Сохраняем SHAP результаты
            if shap_results:
                for key, result in shap_results.items():
                    if 'shap_df' in result:
                        shap_path = output_dir / f'shap_{key}_{timestamp}.csv'
                        result['shap_df'].to_csv(shap_path, index=False)
                        logger.info(f"SHAP results for {key} saved to: {shap_path}")
        
        # Сохраняем JSON отчет
        report_path = output_dir / f'overfitting_report_{timestamp}.json'
        # Удаляем несериализуемые объекты перед сохранением
        report_serializable = report.copy()
        if 'shap_analysis' in report_serializable and report_serializable['shap_analysis']:
            # Сохраняем только метаданные SHAP, не сами значения
            shap_meta = {}
            for key, val in report_serializable['shap_analysis'].items():
                if isinstance(val, dict):
                    shap_meta[key] = {
                        'max_magnitude': val.get('max_magnitude'),
                        'top_features': val.get('top_features', [])
                    }
            report_serializable['shap_analysis'] = shap_meta
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_serializable, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"\nOverfitting report saved to: {report_path}")
        
        # Вывод итогового вердикта
        logger.info("\n" + "=" * 60)
        if report['overfitting_detected']:
            logger.warning("OVERFITTING DETECTED!")
            logger.warning("Model may not generalize well to new data.")
            logger.warning("Consider:")
            logger.warning("  - Increasing regularization")
            logger.warning("  - Reducing model complexity")
            logger.warning("  - Getting more training data")
            logger.warning("  - Feature selection")
        else:
            logger.info("No significant overfitting detected.")
            logger.info("Model appears to generalize well.")
        logger.info("=" * 60)
        
        return report

