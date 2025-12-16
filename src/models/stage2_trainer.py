"""Обучение Stage 2 модели (Multiclass Classifier)."""

import pandas as pd
import numpy as np
import logging
import joblib
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, accuracy_score
)
import xgboost as xgb

from ..training.data_processing import (
    split_data_time_series, 
    apply_combined_balancing
)

logger = logging.getLogger(__name__)


class Stage2Trainer:
    """Тренер для Stage 2 модели (Signal Classifier)."""
    
    def __init__(
        self,
        model_params: Dict[str, Any],
        balance_method: Optional[Union[str, Dict[str, str]]] = None,
        target_size: Optional[Union[int, Dict[str, int]]] = None
    ):
        """
        Инициализирует тренер Stage 2.
        
        Args:
            model_params: Параметры модели XGBoost
            balance_method: Метод балансировки. Может быть:
                - str: один метод для train и val ("combined", "undersampling", "smote", "none")
                - dict: {"train": "combined", "val": "none"} - отдельные методы
            target_size: Целевой размер для каждого класса. Может быть:
                - int: один размер для train и val
                - dict: {"train": 5000, "val": 5000} - отдельные размеры
        """
        self.model_params = model_params.copy()
        
        # Обработка balance_method
        if balance_method is None:
            balance_method = "combined"
        if isinstance(balance_method, str):
            self.balance_method_train = balance_method
            self.balance_method_val = balance_method
        else:
            self.balance_method_train = balance_method.get('train', 'combined')
            self.balance_method_val = balance_method.get('val', 'none')
        
        # Обработка target_size
        if target_size is None:
            target_size = 5000
        if isinstance(target_size, int):
            self.target_size_train = target_size
            self.target_size_val = target_size
        elif isinstance(target_size, dict):
            self.target_size_train = target_size.get('train', 5000)
            self.target_size_val = target_size.get('val', 5000)
        else:
            self.target_size_train = 5000
            self.target_size_val = 5000
        
        # Убеждаемся, что objective = multi:softprob
        self.model_params['objective'] = 'multi:softprob'
        self.model_params['eval_metric'] = 'mlogloss'
        
        # Определяем количество классов
        self.num_class = self.model_params.get('num_class', 4)
        self.model_params['num_class'] = self.num_class
        
        logger.info(f"Stage2Trainer инициализирован: num_class={self.num_class}")
        logger.info(f"  Balance method - Train: {self.balance_method_train}, Val: {self.balance_method_val}")
        logger.info(f"  Target size - Train: {self.target_size_train}, Val: {self.target_size_val}")
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        early_stopping_rounds: int = 50
    ) -> xgb.XGBClassifier:
        """
        Обучает Stage 2 модель.
        
        Args:
            X_train: Признаки для обучения
            y_train: Лейблы для обучения (0: long, 1: short, 2: fake_breakout, 3: volatility_spike)
            X_val: Признаки для валидации
            y_val: Лейблы для валидации
            early_stopping_rounds: Количество раундов для early stopping
        
        Returns:
            Обученная модель
        """
        logger.info(f"Начало обучения Stage 2 модели")
        logger.info(f"Train: {len(X_train)} samples, {X_train.shape[1]} features")
        logger.info(f"Validation: {len(X_val)} samples")
        logger.info(f"Распределение классов в train: {pd.Series(y_train).value_counts().to_dict()}")
        
        # Балансировка классов для train
        X_train_balanced, y_train_balanced = self._apply_balancing(
            X_train, y_train, self.balance_method_train, self.target_size_train, is_train=True
        )
        
        # Балансировка классов для val (обычно не требуется, но поддерживается)
        X_val_balanced, y_val_balanced = self._apply_balancing(
            X_val, y_val, self.balance_method_val, self.target_size_val, is_train=False
        )
        
        logger.info(f"После балансировки: {len(X_train_balanced)} samples")
        logger.info(f"Распределение классов после балансировки: {pd.Series(y_train_balanced).value_counts().to_dict()}")
        
        # Создаем модель
        # В XGBoost 3.x early_stopping_rounds передается в конструктор
        model_params_with_early_stop = self.model_params.copy()
        model_params_with_early_stop['early_stopping_rounds'] = early_stopping_rounds
        model = xgb.XGBClassifier(**model_params_with_early_stop)
        
        # Обучение с early stopping (используем сбалансированные val данные, если балансировка применена)
        model.fit(
            X_train_balanced,
            y_train_balanced,
            eval_set=[(X_val_balanced, y_val_balanced)],
            verbose=False
        )
        
        # Метрики (на сбалансированных данных)
        y_train_pred = model.predict(X_train_balanced)
        y_val_pred = model.predict(X_val_balanced)
        
        train_f1 = f1_score(y_train_balanced, y_train_pred, average='weighted')
        val_f1 = f1_score(y_val, y_val_pred, average='weighted')
        
        logger.info(f"Stage 2 обучение завершено")
        logger.info(f"Train F1 (weighted): {train_f1:.4f}, Val F1 (weighted): {val_f1:.4f}")
        
        # Детальный отчет
        logger.info("\nValidation Classification Report:")
        logger.info(f"\n{classification_report(y_val, y_val_pred)}")
        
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
            'f1_score_weighted': f1_score(y, y_pred, average='weighted'),
            'f1_score_macro': f1_score(y, y_pred, average='macro'),
            'f1_score': f1_score(y, y_pred, average='weighted'),  # Для совместимости
            'precision': precision_score(y, y_pred, average='weighted'),
            'recall': recall_score(y, y_pred, average='weighted'),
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
        
        logger.info(f"Stage 2 Test F1 (weighted): {metrics['f1_score_weighted']:.4f}")
        logger.info(f"Stage 2 Test F1 (macro): {metrics['f1_score_macro']:.4f}")
        logger.info(f"Stage 2 Test Accuracy: {metrics['accuracy']:.4f}")
        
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
        model_path = save_dir / "stage2_model.joblib"
        joblib.dump(model, model_path)
        logger.info(f"Stage 2 модель сохранена: {model_path}")
        
        # Сохраняем метаданные
        model_metadata = {
            'model_type': 'xgb',
            'objective': 'multi:softprob',
            'num_class': self.num_class,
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
        
        metadata_path = save_dir / "stage2_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(model_metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Stage 2 метаданные сохранены: {metadata_path}")
    
    def _apply_balancing(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        method: str,
        target_size: int,
        is_train: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Применяет балансировку согласно указанному методу.
        
        Args:
            X: Признаки
            y: Лейблы
            method: Метод балансировки ("combined", "undersampling", "smote", "none")
            target_size: Целевой размер для каждого класса
            is_train: True если это train данные
        
        Returns:
            Tuple (X_balanced, y_balanced)
        """
        dataset_type = "train" if is_train else "val"
        
        if method == "none":
            logger.info(f"Балансировка {dataset_type}: отключена (none)")
            return X, y
        elif method == "combined":
            logger.info(f"Балансировка {dataset_type}: метод 'combined' (undersampling + SMOTE), target_size={target_size}")
            return apply_combined_balancing(X, y, target_size)
        elif method == "undersampling":
            from ..training.data_processing import apply_undersampling
            logger.info(f"Балансировка {dataset_type}: метод 'undersampling', target_size={target_size}")
            return apply_undersampling(X, y, target_size)
        elif method == "smote":
            from ..training.data_processing import apply_smote
            logger.info(f"Балансировка {dataset_type}: метод 'smote'")
            return apply_smote(X, y)
        else:
            logger.warning(f"Неизвестный метод балансировки '{method}' для {dataset_type}, используем 'combined'")
            return apply_combined_balancing(X, y, target_size)

