"""Управление кэшем для обучения моделей."""

import hashlib
import json
import pickle
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import pandas as pd

logger = logging.getLogger(__name__)


class CacheManager:
    """Менеджер кэша для фичей, pipeline и сырых данных."""
    
    def __init__(self, cache_dir: str = "cache"):
        """
        Инициализирует менеджер кэша.
        
        Args:
            cache_dir: Директория для кэша
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Создаем поддиректории
        (self.cache_dir / "features").mkdir(exist_ok=True)
        (self.cache_dir / "pipeline").mkdir(exist_ok=True)
        (self.cache_dir / "raw_data").mkdir(exist_ok=True)
        
        logger.info(f"CacheManager инициализирован: {self.cache_dir}")
    
    def _generate_hash(self, data: Dict[str, Any]) -> str:
        """
        Генерирует MD5 хеш от словаря параметров.
        
        Args:
            data: Словарь с параметрами
        
        Returns:
            MD5 хеш в виде строки
        """
        # Сортируем ключи для детерминированности
        sorted_data = json.dumps(data, sort_keys=True, default=str)
        return hashlib.md5(sorted_data.encode()).hexdigest()
    
    def get_features_cache_key(
        self,
        stage: int,
        data_params: Dict[str, Any],
        feature_params: Dict[str, Any]
    ) -> str:
        """
        Генерирует ключ кэша для фичей.
        
        Args:
            stage: Номер стадии (1 или 2)
            data_params: Параметры данных
            feature_params: Параметры фичей
        
        Returns:
            Ключ кэша
        """
        cache_params = {
            'stage': stage,
            'data': data_params,
            'features': feature_params
        }
        return self._generate_hash(cache_params)
    
    def get_features(
        self,
        stage: int,
        data_params: Dict[str, Any],
        feature_params: Dict[str, Any]
    ) -> Tuple[Optional[pd.DataFrame], bool]:
        """
        Получает фичи из кэша.
        
        Args:
            stage: Номер стадии (1 или 2)
            data_params: Параметры данных
            feature_params: Параметры фичей
        
        Returns:
            Tuple (DataFrame или None, cache_hit)
        """
        cache_key = self.get_features_cache_key(stage, data_params, feature_params)
        cache_path = self.cache_dir / "features" / f"stage{stage}_features_{cache_key}.parquet"
        
        logger.info(f"  Ключ кэша: {cache_key[:16]}...")
        logger.info(f"  Путь к кэшу: {cache_path}")
        
        if cache_path.exists():
            logger.info(f"  Файл кэша найден, размер: {cache_path.stat().st_size / (1024 * 1024):.2f} MB")
            logger.info(f"  Загрузка фичей из кэша...")
            try:
                # Используем load_dataframe для надежной загрузки (fastparquet по умолчанию)
                from ..data.storage import load_dataframe
                df = load_dataframe(str(cache_path))
                if df is not None and len(df) > 0:
                    logger.info(f"✓ Фичи Stage {stage} загружены из кэша: {len(df):,} строк, {len(df.columns)} колонок")
                    return df, True
                else:
                    logger.warning(f"Кэш загружен, но пуст: {cache_path}")
                    return None, False
            except Exception as e:
                logger.warning(f"Ошибка загрузки кэша фичей: {str(e)}")
                logger.warning(f"Тип ошибки: {type(e).__name__}")
                return None, False
        else:
            logger.info(f"  Файл кэша не найден, фичи будут сгенерированы")
        
        return None, False
    
    def save_features(
        self,
        df: pd.DataFrame,
        stage: int,
        data_params: Dict[str, Any],
        feature_params: Dict[str, Any]
    ) -> bool:
        """
        Сохраняет фичи в кэш.
        
        Args:
            df: DataFrame с фичами
            stage: Номер стадии (1 или 2)
            data_params: Параметры данных
            feature_params: Параметры фичей
        
        Returns:
            True если успешно сохранено
        """
        cache_key = self.get_features_cache_key(stage, data_params, feature_params)
        cache_path = self.cache_dir / "features" / f"stage{stage}_features_{cache_key}.parquet"
        
        try:
            df.to_parquet(cache_path, compression='snappy')
            logger.info(f"Фичи Stage {stage} сохранены в кэш: {cache_path}")
            return True
        except Exception as e:
            logger.error(f"Ошибка сохранения кэша фичей: {str(e)}")
            return False
    
    def get_pipeline_cache_key(
        self,
        data_params: Dict[str, Any],
        feature_params: Dict[str, Any],
        labeling_params: Dict[str, Any],
        balance_params: Dict[str, Any]
    ) -> str:
        """
        Генерирует ключ кэша для pipeline.
        
        Args:
            data_params: Параметры данных
            feature_params: Параметры фичей
            labeling_params: Параметры генерации лейблов
            balance_params: Параметры балансировки
        
        Returns:
            Ключ кэша
        """
        cache_params = {
            'data': data_params,
            'features': feature_params,
            'labeling': labeling_params,
            'balance': balance_params
        }
        return self._generate_hash(cache_params)
    
    def get_pipeline(
        self,
        data_params: Dict[str, Any],
        feature_params: Dict[str, Any],
        labeling_params: Dict[str, Any],
        balance_params: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """
        Получает pipeline из кэша.
        
        Args:
            data_params: Параметры данных
            feature_params: Параметры фичей
            labeling_params: Параметры генерации лейблов
            balance_params: Параметры балансировки
        
        Returns:
            Tuple (pipeline или None, cache_hit)
        """
        cache_key = self.get_pipeline_cache_key(
            data_params, feature_params, labeling_params, balance_params
        )
        cache_path = self.cache_dir / "pipeline" / f"pipeline_{cache_key}.pkl"
        
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    pipeline = pickle.load(f)
                logger.info(f"Pipeline загружен из кэша: {cache_path}")
                return pipeline, True
            except Exception as e:
                logger.warning(f"Ошибка загрузки кэша pipeline: {str(e)}")
                return None, False
        
        return None, False
    
    def save_pipeline(
        self,
        pipeline: Dict[str, Any],
        data_params: Dict[str, Any],
        feature_params: Dict[str, Any],
        labeling_params: Dict[str, Any],
        balance_params: Dict[str, Any]
    ) -> bool:
        """
        Сохраняет pipeline в кэш.
        
        Args:
            pipeline: Словарь с pipeline данными
            data_params: Параметры данных
            feature_params: Параметры фичей
            labeling_params: Параметры генерации лейблов
            balance_params: Параметры балансировки
        
        Returns:
            True если успешно сохранено
        """
        cache_key = self.get_pipeline_cache_key(
            data_params, feature_params, labeling_params, balance_params
        )
        cache_path = self.cache_dir / "pipeline" / f"pipeline_{cache_key}.pkl"
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(pipeline, f)
            logger.info(f"Pipeline сохранен в кэш: {cache_path}")
            return True
        except Exception as e:
            logger.error(f"Ошибка сохранения кэша pipeline: {str(e)}")
            return False
    
    def get_raw_data_path(
        self,
        symbol: str,
        timeframe: str,
        days: int
    ) -> Path:
        """
        Возвращает путь к кэшу сырых данных.
        
        Args:
            symbol: Символ
            timeframe: Таймфрейм
            days: Количество дней
        
        Returns:
            Path к файлу кэша
        """
        return self.cache_dir / "raw_data" / f"{symbol}_{timeframe}_{days}.parquet"

