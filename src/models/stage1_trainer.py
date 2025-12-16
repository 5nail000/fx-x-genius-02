"""Обучение Stage 1 модели (Binary Classifier)."""

import pandas as pd
import numpy as np
import logging
import joblib
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
from collections import Counter
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, accuracy_score
)
import xgboost as xgb

from ..training.data_processing import split_data_time_series, apply_combined_balancing

logger = logging.getLogger(__name__)


class Stage1Trainer:
    """Тренер для Stage 1 модели (Market Activity Detector)."""
    
    def __init__(
        self,
        model_params: Dict[str, Any],
        threshold: float = 0.3,
        balance_method: Optional[Union[str, Dict[str, Any]]] = None,
        target_size: Optional[Union[int, Dict[str, int]]] = None,
        use_sample_weight_val: bool = False
    ):
        """
        Инициализирует тренер Stage 1.
        
        Args:
            model_params: Параметры модели XGBoost
            threshold: Порог для p(signal)
            balance_method: Метод балансировки. Может быть:
                - str: один метод для train и val ("min_class", "combined", "undersampling", "smote", "none")
                - dict: {"train": "min_class", "val": "none"} - отдельные методы
            target_size: Целевой размер для каждого класса. Может быть:
                - int: один размер для train и val (используется для combined/undersampling)
                - dict: {"train": 10000, "val": 10000} - отдельные размеры
            use_sample_weight_val: Если True, использует sample_weight для validation данных в eval_set (учитывает дисбаланс классов)
        """
        self.model_params = model_params.copy()
        self.threshold = threshold
        
        # Обработка balance_method
        if balance_method is None:
            balance_method = "min_class"
        if isinstance(balance_method, str):
            self.balance_method_train = balance_method
            self.balance_method_val = balance_method
        else:
            self.balance_method_train = balance_method.get('train', 'min_class')
            self.balance_method_val = balance_method.get('val', 'min_class')
        
        # Обработка target_size (для Stage 1 обычно не используется, но оставляем для совместимости)
        if target_size is None:
            target_size = None  # Stage 1 использует минимальный размер класса
        if isinstance(target_size, int):
            self.target_size_train = target_size
            self.target_size_val = target_size
        elif isinstance(target_size, dict):
            self.target_size_train = target_size.get('train', None)
            self.target_size_val = target_size.get('val', None)
        else:
            self.target_size_train = None
            self.target_size_val = None
        
        # Убеждаемся, что objective = binary:logistic
        self.model_params['objective'] = 'binary:logistic'
        self.model_params['eval_metric'] = 'logloss'
        
        self.use_sample_weight_val = use_sample_weight_val
        
        logger.info(f"Stage1Trainer инициализирован: threshold={threshold}")
        logger.info(f"  Balance method - Train: {self.balance_method_train}, Val: {self.balance_method_val}")
        logger.info(f"  Use sample weight for validation: {self.use_sample_weight_val}")
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        early_stopping_rounds: int = 50
    ) -> xgb.XGBClassifier:
        """
        Обучает Stage 1 модель.
        
        Args:
            X_train: Признаки для обучения
            y_train: Лейблы для обучения (0 = silence, 1 = signal)
            X_val: Признаки для валидации
            y_val: Лейблы для валидации
            early_stopping_rounds: Количество раундов для early stopping
        
        Returns:
            Обученная модель
        """
        logger.info(f"Начало обучения Stage 1 модели")
        logger.info(f"Train: {len(X_train)} samples, {X_train.shape[1]} features")
        logger.info(f"Validation: {len(X_val)} samples")
        logger.info(f"Распределение классов в train: {pd.Series(y_train).value_counts().to_dict()}")
        logger.info(f"Распределение классов в val: {pd.Series(y_val).value_counts().to_dict()}")
        
        # Балансировка классов для train и val
        X_train_balanced, y_train_balanced = self._apply_balancing(
            X_train, y_train, self.balance_method_train, self.target_size_train, is_train=True
        )
        X_val_balanced, y_val_balanced = self._apply_balancing(
            X_val, y_val, self.balance_method_val, self.target_size_val, is_train=False
        )
        
        logger.info(f"После балансировки train: {len(X_train_balanced)} samples")
        logger.info(f"Распределение классов после балансировки train: {pd.Series(y_train_balanced).value_counts().to_dict()}")
        logger.info(f"После балансировки val: {len(X_val_balanced)} samples")
        logger.info(f"Распределение классов после балансировки val: {pd.Series(y_val_balanced).value_counts().to_dict()}")
        
        # Вычисляем sample_weight для validation, если включено
        sample_weight_val = None
        if self.use_sample_weight_val:
            sample_weight_val = self._compute_sample_weights(y_val_balanced)
            weight_0 = sample_weight_val[y_val_balanced == 0].iloc[0] if (y_val_balanced == 0).any() else 1.0
            weight_1 = sample_weight_val[y_val_balanced == 1].iloc[0] if (y_val_balanced == 1).any() else 1.0
            logger.info(f"Sample weights для validation: класс 0 = {weight_0:.4f}, класс 1 = {weight_1:.4f}")
        
        # Создаем модель
        # В XGBoost 3.x early_stopping_rounds передается в конструктор
        model_params_with_early_stop = self.model_params.copy()
        model_params_with_early_stop['early_stopping_rounds'] = early_stopping_rounds
        model = xgb.XGBClassifier(**model_params_with_early_stop)
        
        # Обучение с early stopping (используем сбалансированные validation данные)
        # В XGBoost sample_weight_eval_set принимает список весов для каждого набора в eval_set
        fit_params = {
            'eval_set': [(X_val_balanced, y_val_balanced)],
            'verbose': False
        }
        if sample_weight_val is not None:
            fit_params['sample_weight_eval_set'] = [sample_weight_val]
        
        model.fit(
            X_train_balanced,
            y_train_balanced,
            **fit_params
        )
        
        # Метрики (на сбалансированных данных)
        y_train_pred = model.predict(X_train_balanced)
        y_val_pred = model.predict(X_val_balanced)
        
        train_f1 = f1_score(y_train_balanced, y_train_pred)
        val_f1 = f1_score(y_val_balanced, y_val_pred)
        
        logger.info(f"Stage 1 обучение завершено")
        logger.info(f"Train F1: {train_f1:.4f}, Val F1: {val_f1:.4f}")
        
        # Детальный отчет (на сбалансированных validation данных)
        logger.info("\nValidation Classification Report (на сбалансированных данных):")
        logger.info(f"\n{classification_report(y_val_balanced, y_val_pred)}")
        
        return model
    
    def get_metrics(
        self,
        model: xgb.XGBClassifier,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Dict[str, Any]:
        """
        Вычисляет метрики на данных.
        
        Args:
            model: Обученная модель
            X: Признаки
            y: Лейблы
        
        Returns:
            Словарь с метриками
        """
        y_pred = model.predict(X)
        
        metrics = {
            'f1_score': f1_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'accuracy': accuracy_score(y, y_pred),
            'classification_report': classification_report(y, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist()
        }
        
        return metrics
    
    def evaluate(
        self,
        model: xgb.XGBClassifier,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Оценивает модель на тестовых данных.
        
        Args:
            model: Обученная модель
            X_test: Тестовые признаки
            y_test: Тестовые лейблы
        
        Returns:
            Словарь с метриками
        """
        metrics = self.get_metrics(model, X_test, y_test)
        
        logger.info(f"Stage 1 Test F1: {metrics['f1_score']:.4f}")
        logger.info(f"Stage 1 Test Accuracy: {metrics['accuracy']:.4f}")
        
        return metrics
    
    def save_model(
        self,
        model: xgb.XGBClassifier,
        save_dir: Path,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Сохраняет модель и метаданные.
        
        Args:
            model: Обученная модель
            save_dir: Директория для сохранения
            metadata: Дополнительные метаданные
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Сохраняем модель
        model_path = save_dir / "stage1_model.joblib"
        joblib.dump(model, model_path)
        logger.info(f"Stage 1 модель сохранена: {model_path}")
        
        # Сохраняем метаданные
        model_metadata = {
            'model_type': 'xgb',
            'objective': 'binary:logistic',
            'threshold': self.threshold,
            'balance_method': {
                'train': self.balance_method_train,
                'val': self.balance_method_val
            },
            'target_size': {
                'train': self.target_size_train,
                'val': self.target_size_val
            },
            'model_params': self.model_params,
            'n_features': model.n_features_in_,
            'feature_names': list(model.feature_names_in_) if hasattr(model, 'feature_names_in_') else None
        }
        
        if metadata:
            model_metadata.update(metadata)
        
        metadata_path = save_dir / "stage1_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(model_metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Stage 1 метаданные сохранены: {metadata_path}")
    
    def _apply_balancing(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        method: str,
        target_size: Optional[int],
        is_train: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Применяет балансировку согласно указанному методу.
        
        Args:
            X: Признаки
            y: Лейблы
            method: Метод балансировки ("min_class", "combined", "undersampling", "smote", "none")
            target_size: Целевой размер для каждого класса (используется для combined/undersampling)
            is_train: True если это train данные
        
        Returns:
            Tuple (X_balanced, y_balanced)
        """
        dataset_type = "train" if is_train else "val"
        
        if method == "none":
            logger.info(f"Балансировка {dataset_type}: отключена (none)")
            return X, y
        elif method == "min_class":
            from ..training.data_processing import apply_stage1_balancing
            logger.info(f"Балансировка {dataset_type}: метод 'min_class' (по минимальному классу)")
            return apply_stage1_balancing(X, y)
        elif method == "combined":
            from ..training.data_processing import apply_combined_balancing
            if target_size is None:
                # Если target_size не указан, используем минимальный размер класса
                min_class_size = min(Counter(y).values())
                target_size = min_class_size
                logger.info(f"Балансировка {dataset_type}: метод 'combined', target_size={target_size} (автоматически)")
            else:
                logger.info(f"Балансировка {dataset_type}: метод 'combined', target_size={target_size}")
            return apply_combined_balancing(X, y, target_size)
        elif method == "undersampling":
            from ..training.data_processing import apply_undersampling
            if target_size is None:
                # Если target_size не указан, используем минимальный размер класса
                min_class_size = min(Counter(y).values())
                target_size = min_class_size
                logger.info(f"Балансировка {dataset_type}: метод 'undersampling', target_size={target_size} (автоматически)")
            else:
                logger.info(f"Балансировка {dataset_type}: метод 'undersampling', target_size={target_size}")
            return apply_undersampling(X, y, target_size)
        elif method == "smote":
            from ..training.data_processing import apply_smote
            logger.info(f"Балансировка {dataset_type}: метод 'smote'")
            return apply_smote(X, y)
        else:
            logger.warning(f"Неизвестный метод балансировки '{method}' для {dataset_type}, используем 'min_class'")
            from ..training.data_processing import apply_stage1_balancing
            return apply_stage1_balancing(X, y)
    
    def _compute_sample_weights(self, y: pd.Series) -> pd.Series:
        """
        Вычисляет sample weights для учета дисбаланса классов.
        
        Args:
            y: Лейблы
        
        Returns:
            Series с весами для каждого образца
        """
        class_counts = Counter(y)
        
        if len(class_counts) != 2:
            logger.warning("Sample weights поддерживаются только для бинарной классификации")
            return pd.Series(1.0, index=y.index)
        
        # Вычисляем веса: минорный класс получает больший вес
        count_0 = class_counts.get(0, 0)
        count_1 = class_counts.get(1, 0)
        
        if count_0 == 0 or count_1 == 0:
            return pd.Series(1.0, index=y.index)
        
        # Вес для класса 0 (majority)
        weight_0 = 1.0
        # Вес для класса 1 (minority) = соотношение классов
        weight_1 = count_0 / count_1
        
        # Создаем Series с весами
        weights = pd.Series(index=y.index, dtype=float)
        weights[y == 0] = weight_0
        weights[y == 1] = weight_1
        
        return weights

