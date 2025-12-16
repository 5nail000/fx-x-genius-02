"""Основной пайплайн обучения двухэтапной модели."""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from ..utils.config import load_config, validate_config
from ..utils.logging import setup_logger
from ..data.loader import load_ticks_by_days
from ..data.aggregator import aggregate_ticks_to_bars
from ..data.storage import load_dataframe, save_dataframe, load_bars_by_pattern
from ..features.stage1 import generate_stage1_features
from ..features.stage2 import generate_stage2_features
from ..training.labeling import (
    generate_labels_stage1, 
    generate_labels_stage2,
    encode_labels_for_stage1, 
    encode_labels_for_stage2
)
from ..training.data_processing import split_data_time_series
from ..training.cache_manager import CacheManager
from ..training.experiment_manager import ExperimentManager
from ..models.stage1_trainer import Stage1Trainer
from ..models.stage2_trainer import Stage2Trainer
from ..models.overfitting_monitor import OverfittingMonitor
from ..models.threshold_optimizer import ThresholdOptimizer

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """Основной пайплайн обучения двухэтапной модели."""
    
    def __init__(
        self,
        config_path: str,
        experiment_name: str
    ):
        """
        Инициализирует пайплайн обучения.
        
        Args:
            config_path: Путь к конфигу эксперимента
            experiment_name: Имя эксперимента
        """
        self.config = load_config(config_path)
        validate_config(self.config)
        
        self.experiment_name = experiment_name
        self.experiment_manager = ExperimentManager()
        self.cache_manager = CacheManager()
        
        # Создаем папку эксперимента
        self.experiment_dir = self.experiment_manager.create_experiment(
            experiment_name,
            config_path
        )
        
        # Настраиваем логгер для эксперимента
        setup_logger(
            experiment_name=experiment_name,
            log_level=self.config.get('logging', {}).get('level', 'INFO')
        )
        
        logger.info(f"TrainingPipeline инициализирован для эксперимента: {experiment_name}")
        
        # Сохраняем исходные данные для использования в Stage 2
        self.raw_data = None
    
    def load_data(self) -> pd.DataFrame:
        """
        Загружает данные для обучения.
        
        Returns:
            DataFrame с барами
        """
        data_config = self.config['data']
        symbol = data_config['symbol']
        timeframe = data_config['timeframe']
        data_days = data_config['data_days']
        
        logger.info(f"Загрузка данных: {symbol}, {timeframe}, {data_days} дней")
        
        # Проверяем кэш сырых данных
        cache_path = self.cache_manager.get_raw_data_path(symbol, timeframe, data_days)
        
        if cache_path.exists():
            logger.info(f"Загрузка данных из кэша: {cache_path}")
            df = load_dataframe(str(cache_path))
            if df is not None:
                return df
        
        # Если кэша нет, сначала проверяем наличие баров в data/raw/bars/
        logger.info("Проверка наличия баров в data/raw/bars/...")
        bars_df = load_bars_by_pattern(symbol, timeframe)
        
        if bars_df is not None and len(bars_df) > 0:
            # Бары найдены - загружаем их и сохраняем в кэш
            logger.info(f"Бары найдены в data/raw/bars/, загружено: {len(bars_df)} строк")
            save_dataframe(bars_df, str(cache_path))
            return bars_df
        
        # Баров нет - если use_ticks: true, загружаем тики и агрегируем
        if data_config.get('use_ticks', False):
            logger.info("Бары не найдены, загрузка тиков из MT5...")
            ticks_df = load_ticks_by_days(symbol, data_days)
            
            if ticks_df is None or len(ticks_df) == 0:
                raise ValueError(f"Не удалось загрузить тики для {symbol}")
            
            # Агрегируем в бары
            logger.info(f"Агрегация тиков в бары {timeframe}...")
            bars_df = aggregate_ticks_to_bars(ticks_df, timeframe)
            
            if bars_df is None or len(bars_df) == 0:
                raise ValueError(f"Не удалось агрегировать тики в бары")
            
            # Сохраняем в кэш
            save_dataframe(bars_df, str(cache_path))
            
            return bars_df
        else:
            # Баров нет и use_ticks: false - ошибка
            raise ValueError(
                f"Не удалось загрузить бары для {symbol} {timeframe}. "
                f"Бары не найдены в data/raw/bars/ и use_ticks: false. "
                f"Установите use_ticks: true в конфиге для автоматической загрузки тиков из MT5."
            )
    
    def prepare_stage1_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Подготавливает данные для Stage 1.
        
        Args:
            df: DataFrame с барами
        
        Returns:
            DataFrame с фичами Stage 1 и лейблами
        """
        labeling_config = self.config['labeling']
        stage1_config = self.config['stage1']
        
        logger.info("Подготовка данных для Stage 1...")
        
        # Генерируем лейблы для Stage 1 (простое определение движения)
        stage1_labeling = labeling_config.get('stage1', {})
        df_labeled = generate_labels_stage1(
            df,
            movement_threshold=stage1_labeling.get('movement_threshold', 1.5),
            look_ahead=stage1_labeling.get('look_ahead', 20),
            min_movement_pips=stage1_labeling.get('min_movement_pips', 3.0)
        )
        
        # Кодируем лейблы для Stage 1
        logger.info("Кодирование лейблов Stage 1...")
        df_labeled = encode_labels_for_stage1(df_labeled)
        logger.info("✓ Лейблы Stage 1 закодированы")
        
        # Проверяем кэш фичей Stage 1
        logger.info("Проверка кэша фичей Stage 1...")
        data_params = {
            'symbol': self.config['data']['symbol'],
            'timeframe': self.config['data']['timeframe'],
            'data_days': self.config['data']['data_days']
        }
        
        # Получаем список исключенных фичей из конфига
        exclude_features_config = stage1_config.get('features', {}).get('exclude_features', {})
        exclude_features = None
        if exclude_features_config.get('enabled', False):
            exclude_features = exclude_features_config.get('features', [])
            if exclude_features:
                logger.info(f"Исключение фичей из эксперимента: {exclude_features}")
        
        # Включаем exclude_features в feature_params для правильного кэширования
        feature_params = stage1_config['features'].copy()
        if exclude_features:
            feature_params['exclude_features'] = sorted(exclude_features)  # Сортируем для консистентности
        
        logger.info(f"  Параметры данных: {data_params}")
        logger.info(f"  Параметры фичей: {list(feature_params.keys()) if isinstance(feature_params, dict) else 'N/A'}")
        
        logger.info("  Вызов cache_manager.get_features()...")
        df_features, cache_hit = self.cache_manager.get_features(
            stage=1,
            data_params=data_params,
            feature_params=feature_params
        )
        logger.info(f"  get_features() вернул результат: cache_hit={cache_hit}")
        
        if cache_hit:
            logger.info("✓ Фичи Stage 1 загружены из кэша")
            # Фильтруем исключенные фичи из загруженного кэша
            if exclude_features:
                excluded_cols = [col for col in exclude_features if col in df_features.columns]
                if excluded_cols:
                    df_features = df_features.drop(columns=excluded_cols)
                    logger.info(f"✓ Исключены фичи из кэша: {excluded_cols}")
        else:
            # Генерируем фичи Stage 1
            logger.info("Генерация фичей Stage 1...")
            logger.info("  Это может занять несколько минут...")
            
            df_features = generate_stage1_features(df_labeled, exclude_features=exclude_features)
            logger.info("✓ Фичи Stage 1 сгенерированы")
            
            # Сохраняем в кэш
            logger.info("Сохранение фичей Stage 1 в кэш...")
            self.cache_manager.save_features(
                df_features,
                stage=1,
                data_params=data_params,
                feature_params=feature_params
            )
            logger.info("✓ Фичи Stage 1 сохранены в кэш")
        
        # Объединяем фичи и лейблы
        logger.info("Объединение фичей и лейблов...")
        df_features['label_stage1'] = df_labeled['label_stage1']
        logger.info(f"✓ Данные Stage 1 готовы: {len(df_features)} строк, {len(df_features.columns)} колонок")
        
        return df_features
    
    def prepare_stage2_data(self, df_stage1: pd.DataFrame) -> pd.DataFrame:
        """
        Подготавливает данные для Stage 2 (только signal строки).
        
        Args:
            df_stage1: DataFrame с данными Stage 1
        
        Returns:
            DataFrame с фичами Stage 2 и лейблами (только signal)
        """
        labeling_config = self.config['labeling']
        stage2_config = self.config['stage2']
        
        logger.info("Подготовка данных для Stage 2...")
        
        # Фильтруем только signal строки из Stage 1
        df_signal = df_stage1[df_stage1['label_stage1'] == 1].copy()
        
        logger.info(f"Signal строк для Stage 2: {len(df_signal)}")
        
        # Генерируем детальные лейблы для Stage 2 (классификация типа сигнала)
        # Используем исходные данные для генерации лейблов
        stage2_labeling = labeling_config.get('stage2', {})
        
        # Берем исходные данные только для signal индексов
        raw_signal_data = self.raw_data.loc[df_signal.index].copy()
        
        df_labeled_stage2 = generate_labels_stage2(
            raw_signal_data,
            atr_multiplier=stage2_labeling.get('atr_multiplier', 2.0),
            look_ahead=stage2_labeling.get('look_ahead', 30),
            min_pips=stage2_labeling.get('min_pips', 10.0),
            fake_breakout_threshold=stage2_labeling.get('fake_breakout_threshold', 0.7)
        )
        
        # Объединяем лейблы с данными (выравниваем по индексу)
        df_signal['label'] = df_labeled_stage2.loc[df_signal.index, 'label']
        
        # Кодируем лейблы для Stage 2
        df_signal = encode_labels_for_stage2(df_signal)
        
        # Проверяем кэш фичей Stage 2
        data_params = {
            'symbol': self.config['data']['symbol'],
            'timeframe': self.config['data']['timeframe'],
            'data_days': self.config['data']['data_days']
        }
        feature_params = stage2_config['features']
        
        df_features, cache_hit = self.cache_manager.get_features(
            stage=2,
            data_params=data_params,
            feature_params=feature_params
        )
        
        if not cache_hit:
            # Генерируем фичи Stage 2
            logger.info("Генерация фичей Stage 2...")
            # Нужно восстановить исходные колонки для генерации фичей
            df_features = generate_stage2_features(df_signal)
            
            # Сохраняем в кэш
            self.cache_manager.save_features(
                df_features,
                stage=2,
                data_params=data_params,
                feature_params=feature_params
            )
        else:
            # Фильтруем только signal строки из кэша
            df_features = df_features[df_features.index.isin(df_signal.index)]
        
        # Объединяем фичи и лейблы
        df_features['label_stage2'] = df_signal['label_stage2']
        
        return df_features
    
    def train_stage1(self, df_stage1: pd.DataFrame):
        """
        Обучает Stage 1 модель.
        
        Args:
            df_stage1: DataFrame с данными Stage 1
        """
        stage1_config = self.config['stage1']
        validation_config = self.config.get('validation', {})
        
        logger.info("=" * 80)
        logger.info("Обучение Stage 1 модели")
        logger.info("=" * 80)
        
        # Разделяем данные
        train_df, cal_df, val_df, test_df = split_data_time_series(
            df_stage1,
            train_split=validation_config.get('train_split', 0.7),
            val_split=validation_config.get('val_split', 0.15),
            test_split=validation_config.get('test_split', 0.15)
        )
        
        # Подготавливаем признаки и лейблы
        feature_cols = [c for c in df_stage1.columns if c not in ['open', 'high', 'low', 'close', 'volume', 'label', 'label_stage1']]
        
        X_train = train_df[feature_cols]
        y_train = train_df['label_stage1']
        X_val = val_df[feature_cols]
        y_val = val_df['label_stage1']
        X_test = test_df[feature_cols]
        y_test = test_df['label_stage1']
        
        # Создаем тренер
        # Поддержка отдельной балансировки для train и val
        balance_config = stage1_config.get('balance_method', 'min_class')
        target_size_config = stage1_config.get('target_size', None)
        
        trainer = Stage1Trainer(
            model_params=stage1_config['model']['params'],
            threshold=stage1_config.get('threshold', 0.3),
            balance_method=balance_config,
            target_size=target_size_config,
            use_sample_weight_val=stage1_config.get('use_sample_weight_val', False)
        )
        
        # Обучаем модель
        model = trainer.train(
            X_train, y_train,
            X_val, y_val,
            early_stopping_rounds=stage1_config['model']['params'].get('early_stopping_rounds', 50)
        )
        
        # Оцениваем на тесте
        test_metrics = trainer.evaluate(model, X_test, y_test)
        
        # Получаем метрики на train и val для мониторинга
        train_metrics = trainer.get_metrics(model, X_train, y_train)
        val_metrics = trainer.get_metrics(model, X_val, y_val)
        
        # Сохраняем модель и метрики
        trainer.save_model(
            model,
            self.experiment_dir / "models",
            metadata={'feature_cols': feature_cols}
        )
        
        self.experiment_manager.save_metrics(
            self.experiment_name,
            stage=1,
            metrics=test_metrics
        )
        
        # Мониторинг переобучения для Stage 1 (бинарная модель)
        monitor_config = stage1_config.get('monitoring', {})
        monitor_report = None
        pr_auc = None
        if monitor_config.get('enabled', True):
            logger.info("\n" + "=" * 80)
            logger.info("Мониторинг переобучения Stage 1 (Binary Model)")
            logger.info("=" * 80)
            
            monitor = OverfittingMonitor(
                threshold=monitor_config.get('threshold', 0.1),
                model_type='binary'
            )
            
            monitor_output_dir = self.experiment_dir / "monitoring" / "stage1"
            monitor_report = monitor.create_overfitting_report(
                model=model,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                test_metrics=test_metrics,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                feature_names=feature_cols,
                output_dir=monitor_output_dir,
                include_shap=monitor_config.get('include_shap', False)
            )
            
            # Извлекаем PR-AUC из отчета
            if monitor_report and 'pr_auc' in monitor_report:
                pr_auc = monitor_report['pr_auc']
            
            logger.info(f"Мониторинг Stage 1 завершен. Отчеты сохранены в: {monitor_output_dir}")
        
        # Если PR-AUC не был вычислен, вычисляем его отдельно
        if pr_auc is None:
            try:
                from sklearn.metrics import precision_recall_curve, auc
                y_val_proba = model.predict_proba(X_val)[:, 1]
                precision_vals, recall_vals, _ = precision_recall_curve(y_val, y_val_proba)
                pr_auc = auc(recall_vals, precision_vals)
            except Exception as e:
                logger.warning(f"Не удалось вычислить PR-AUC: {str(e)}")
                pr_auc = None
        
        # Сохраняем ключевые метрики для итогового вывода
        self.stage1_key_metrics = {
            'test_f1': test_metrics.get('f1_score', 0.0),
            'test_precision': test_metrics.get('precision', 0.0),
            'test_recall': test_metrics.get('recall', 0.0),
            'val_f1': val_metrics.get('f1_score', 0.0),
            'pr_auc': pr_auc,
            'val_test_gap': val_metrics.get('f1_score', 0.0) - test_metrics.get('f1_score', 0.0),
            'optimal_threshold': None,
            'signal_rate': None
        }
        
        # Оптимизация порога для Stage 1 (бинарная модель)
        threshold_config = stage1_config.get('threshold_optimization', {})
        threshold_result = None
        if threshold_config.get('enabled', False):
            logger.info("\n" + "=" * 80)
            logger.info("Оптимизация порога Stage 1 (Binary Model)")
            logger.info("=" * 80)
            
            optimizer = ThresholdOptimizer(model_type='binary')
            
            threshold_output_dir = self.experiment_dir / "threshold_optimization" / "stage1"
            threshold_result = optimizer.create_optimization_report(
                model=model,
                X_val=X_val,
                y_val=y_val,
                model_type='binary',
                output_dir=threshold_output_dir,
                min_recall=threshold_config.get('min_recall', 0.7),
                min_precision=threshold_config.get('min_precision', 0.5),
                target_signal_rate=threshold_config.get('target_signal_rate', None),
                signal_rate_tolerance=threshold_config.get('signal_rate_tolerance', 0.1)
            )
            
            # Обновляем threshold в тренере, если нужно
            if threshold_config.get('update_threshold', False):
                trainer.threshold = threshold_result['optimal_threshold']
                logger.info(f"Threshold обновлен: {trainer.threshold:.4f}")
            
            logger.info(f"Оптимизация порога Stage 1 завершена. Отчеты сохранены в: {threshold_output_dir}")
            logger.info(f"Рекомендуемый threshold: {threshold_result['optimal_threshold']:.4f}")
            
            # Сохраняем threshold и signal_rate для итогового вывода
            self.stage1_key_metrics['optimal_threshold'] = threshold_result.get('optimal_threshold', None)
            self.stage1_key_metrics['signal_rate'] = threshold_result.get('signal_rate', None)
        
        return model
    
    def train_stage2(self, df_stage2: pd.DataFrame):
        """
        Обучает Stage 2 модель.
        
        Args:
            df_stage2: DataFrame с данными Stage 2
        """
        stage2_config = self.config['stage2']
        validation_config = self.config.get('validation', {})
        
        logger.info("=" * 80)
        logger.info("Обучение Stage 2 модели")
        logger.info("=" * 80)
        
        # Разделяем данные
        train_df, cal_df, val_df, test_df = split_data_time_series(
            df_stage2,
            train_split=validation_config.get('train_split', 0.7),
            val_split=validation_config.get('val_split', 0.15),
            test_split=validation_config.get('test_split', 0.15)
        )
        
        # Подготавливаем признаки и лейблы
        feature_cols = [c for c in df_stage2.columns if c not in ['open', 'high', 'low', 'close', 'volume', 'label', 'label_stage2']]
        
        X_train = train_df[feature_cols]
        y_train = train_df['label_stage2']
        X_val = val_df[feature_cols]
        y_val = val_df['label_stage2']
        X_test = test_df[feature_cols]
        y_test = test_df['label_stage2']
        
        # Создаем тренер
        # Поддержка отдельной балансировки для train и val
        balance_config = stage2_config.get('balance_method', 'combined')
        target_size_config = stage2_config.get('target_size', 5000)
        
        trainer = Stage2Trainer(
            model_params=stage2_config['model']['params'],
            balance_method=balance_config,
            target_size=target_size_config
        )
        
        # Обучаем модель
        model = trainer.train(
            X_train, y_train,
            X_val, y_val,
            early_stopping_rounds=stage2_config['model']['params'].get('early_stopping_rounds', 50)
        )
        
        # Оцениваем на тесте
        test_metrics = trainer.evaluate(model, X_test, y_test)
        
        # Получаем метрики на train и val для мониторинга
        train_metrics = trainer.get_metrics(model, X_train, y_train)
        val_metrics = trainer.get_metrics(model, X_val, y_val)
        
        # Сохраняем модель и метрики
        trainer.save_model(
            model,
            self.experiment_dir / "models",
            metadata={'feature_cols': feature_cols}
        )
        
        self.experiment_manager.save_metrics(
            self.experiment_name,
            stage=2,
            metrics=test_metrics
        )
        
        # Мониторинг переобучения для Stage 2 (мультиклассовая модель)
        monitor_config = stage2_config.get('monitoring', {})
        if monitor_config.get('enabled', True):
            logger.info("\n" + "=" * 80)
            logger.info("Мониторинг переобучения Stage 2 (Multiclass Model)")
            logger.info("=" * 80)
            
            monitor = OverfittingMonitor(
                threshold=monitor_config.get('threshold', 0.1),
                model_type='multiclass'
            )
            
            monitor_output_dir = self.experiment_dir / "monitoring" / "stage2"
            
            # Определяем редкие классы для анализа (если указаны)
            rare_classes = monitor_config.get('rare_classes', None)
            if rare_classes is None and monitor_config.get('include_shap', False):
                # Автоматически определяем редкие классы (менее 5% от общего количества)
                class_counts = pd.Series(y_train).value_counts()
                total = len(y_train)
                rare_classes = class_counts[class_counts / total < 0.05].index.tolist()
            
            monitor_report = monitor.create_overfitting_report(
                model=model,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                test_metrics=test_metrics,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                feature_names=feature_cols,
                output_dir=monitor_output_dir,
                include_shap=monitor_config.get('include_shap', False),
                rare_classes=rare_classes
            )
            
            logger.info(f"Мониторинг Stage 2 завершен. Отчеты сохранены в: {monitor_output_dir}")
        
        # Оптимизация порога для Stage 2 (мультиклассовая модель)
        threshold_config = stage2_config.get('threshold_optimization', {})
        if threshold_config.get('enabled', False):
            logger.info("\n" + "=" * 80)
            logger.info("Оптимизация порога Stage 2 (Multiclass Model)")
            logger.info("=" * 80)
            
            optimizer = ThresholdOptimizer(model_type='multiclass')
            
            threshold_output_dir = self.experiment_dir / "threshold_optimization" / "stage2"
            
            # Определяем названия классов
            class_names = threshold_config.get('class_names', None)
            if class_names is None:
                # Пробуем определить из данных
                unique_classes = sorted(pd.Series(y_train).unique())
                class_names = [f'class_{i}' for i in unique_classes]
            
            threshold_result = optimizer.create_optimization_report(
                model=model,
                X_val=X_val,
                y_val=y_val,
                model_type='multiclass',
                output_dir=threshold_output_dir,
                class_names=class_names,
                metric=threshold_config.get('metric', 'f1')
            )
            
            logger.info(f"Оптимизация порога Stage 2 завершена. Отчеты сохранены в: {threshold_output_dir}")
            logger.info(f"Рекомендуемый общий threshold: {threshold_result['general_threshold']:.4f}")
        
        return model
    
    def run(self, skip_stage2: bool = False):
        """
        Запускает полный пайплайн обучения.
        
        Args:
            skip_stage2: Если True, пропускает обучение Stage 2
        """
        logger.info("=" * 80)
        logger.info(f"Запуск пайплайна обучения: {self.experiment_name}")
        if skip_stage2:
            logger.info("Режим: только Stage 1 (Stage 2 будет пропущен)")
        logger.info("=" * 80)
        
        # 1. Загрузка данных
        df = self.load_data()
        
        # Вычисляем реальный период данных
        if len(df) > 0 and isinstance(df.index, pd.DatetimeIndex):
            date_from = df.index.min()
            date_to = df.index.max()
            actual_days = (date_to - date_from).days
            logger.info(f"Загружено данных: {len(df):,} строк")
            logger.info(f"Период данных: {date_from.strftime('%Y-%m-%d')} - {date_to.strftime('%Y-%m-%d')} ({actual_days} дней)")
        else:
            logger.info(f"Загружено данных: {len(df):,} строк")
        
        # Сохраняем исходные данные для Stage 2
        self.raw_data = df.copy()
        
        # 2. Подготовка данных для Stage 1
        logger.info("")
        logger.info("-" * 80)
        logger.info("ШАГ 2: Подготовка данных для Stage 1")
        logger.info("-" * 80)
        df_stage1 = self.prepare_stage1_data(df)
        logger.info(f"✓ Данные Stage 1 подготовлены: {len(df_stage1):,} строк")
        logger.info("")
        
        # 3. Обучение Stage 1
        logger.info("-" * 80)
        logger.info("ШАГ 3: Обучение Stage 1 модели")
        logger.info("-" * 80)
        stage1_model = self.train_stage1(df_stage1)
        logger.info("✓ Stage 1 модель обучена")
        logger.info("")
        
        # 4. Подготовка данных для Stage 2 (только если не пропускаем)
        if not skip_stage2:
            logger.info("-" * 80)
            logger.info("ШАГ 4: Подготовка данных для Stage 2")
            logger.info("-" * 80)
            df_stage2 = self.prepare_stage2_data(df_stage1)
            logger.info(f"✓ Данные Stage 2 подготовлены: {len(df_stage2):,} строк")
            logger.info("")
            
            # 5. Обучение Stage 2
            logger.info("-" * 80)
            logger.info("ШАГ 5: Обучение Stage 2 модели")
            logger.info("-" * 80)
            stage2_model = self.train_stage2(df_stage2)
            logger.info("✓ Stage 2 модель обучена")
            logger.info("")
        else:
            logger.info("")
            logger.info("-" * 80)
            logger.info("Stage 2 пропущен (--stage1-only)")
            logger.info("-" * 80)
            logger.info("")
            df_stage2 = None
            stage2_model = None
        
        # Итоговое логирование
        logger.info("")
        logger.info("=" * 80)
        logger.info("=" * 80)
        logger.info("✓ ПАЙПЛАЙН ОБУЧЕНИЯ ЗАВЕРШЕН УСПЕШНО!")
        logger.info("=" * 80)
        logger.info("=" * 80)
        logger.info("")
        logger.info("ИТОГИ ЭКСПЕРИМЕНТА:")
        logger.info(f"  Эксперимент: {self.experiment_name}")
        logger.info(f"  Символ: {self.config['data']['symbol']}")
        logger.info(f"  Таймфрейм: {self.config['data']['timeframe']}")
        if len(df) > 0 and isinstance(df.index, pd.DatetimeIndex):
            date_from = df.index.min()
            date_to = df.index.max()
            actual_days = (date_to - date_from).days
            logger.info(f"  Период данных: {date_from.strftime('%Y-%m-%d')} - {date_to.strftime('%Y-%m-%d')} ({actual_days} дней)")
        logger.info(f"  Всего баров: {len(df):,}")
        logger.info(f"  Stage 1 строк: {len(df_stage1):,}")
        if not skip_stage2 and df_stage2 is not None:
            logger.info(f"  Stage 2 строк: {len(df_stage2):,}")
        else:
            logger.info(f"  Stage 2: пропущен")
        logger.info("")
        
        # Ключевые метрики Stage 1
        if stage1_model is not None and hasattr(self, 'stage1_key_metrics'):
            logger.info("КЛЮЧЕВЫЕ МЕТРИКИ STAGE 1:")
            metrics = self.stage1_key_metrics
            logger.info(f"  Test F1:        {metrics['test_f1']:.4f}")
            logger.info(f"  Test Precision: {metrics['test_precision']:.4f}")
            logger.info(f"  Test Recall:    {metrics['test_recall']:.4f}")
            logger.info(f"  Val F1:         {metrics['val_f1']:.4f}")
            if metrics['pr_auc'] is not None:
                logger.info(f"  PR-AUC:         {metrics['pr_auc']:.4f}")
            logger.info(f"  Val-Test Gap:   {metrics['val_test_gap']:.4f}")
            if metrics['optimal_threshold'] is not None:
                logger.info(f"  Optimal Threshold: {metrics['optimal_threshold']:.4f}")
            if metrics['signal_rate'] is not None:
                logger.info(f"  Signal Rate:    {metrics['signal_rate']:.2%}")
            logger.info("")
        
        logger.info("СОХРАНЕНО:")
        logger.info(f"  Модели: experiments/{self.experiment_name}/models/")
        logger.info(f"  Метрики: experiments/{self.experiment_name}/metrics/")
        logger.info(f"  Логи: experiments/{self.experiment_name}/logs/")
        logger.info("")
        logger.info("=" * 80)
        logger.info("=" * 80)
        logger.info("")
        
        return stage1_model, stage2_model

