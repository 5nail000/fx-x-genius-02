"""Фичи для Stage 2 - Signal Classifier.

Stage 2 классифицирует тип сигнала (long, short, long_sl, short_sl).
Использует полный набор фичей, включая мультитаймфреймные.
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional

from .base import generate_base_features
from .stage1 import generate_stage1_features

logger = logging.getLogger(__name__)


def generate_stage2_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Генерирует фичи для Stage 2 - Signal Classifier.
    
    Включает:
    - Все фичи из Stage 1
    - Мультитаймфреймные фичи (M5, M15, H1)
    - Расширенные индикаторы
    - Статистические фичи (skew, kurtosis)
    - Временные фичи
    
    Args:
        df: DataFrame с колонками open, high, low, close, volume
    
    Returns:
        DataFrame с фичами Stage 2
    """
    # Начинаем с фичей Stage 1
    df = generate_stage1_features(df)
    
    # Добавляем базовые фичи (если их еще нет)
    if 'rsi' not in df.columns:
        df = generate_base_features(df)
    
    # ============================================================
    # Расширенные индикаторы
    # ============================================================
    
    # RSI на разных окнах
    import ta
    df['rsi_7'] = ta.momentum.RSIIndicator(df['close'], window=7).rsi()
    df['rsi_21'] = ta.momentum.RSIIndicator(df['close'], window=21).rsi()
    
    # RSI тренды
    df['rsi_trend_1h'] = (df['rsi'] > df['rsi'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['rsi_mean_1h'] = df['rsi'].rolling(window=60).mean() if len(df) >= 60 else df['rsi']
    df['rsi_diff_1h'] = df['rsi'] - df['rsi'].shift(60) if len(df) >= 60 else 0
    
    # MACD тренды
    df['macd_trend_1h'] = (df['macd'] > df['macd'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['macd_diff_1h'] = df['macd'] - df['macd'].shift(60) if len(df) >= 60 else 0
    
    # EMA тренды
    df['ema_13_trend_1h'] = (df['ema_13'] > df['ema_13'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['ema_13_diff_1h'] = df['ema_13'] - df['ema_13'].shift(60) if len(df) >= 60 else 0
    
    # SMA тренды
    df['sma_34_trend_1h'] = (df['sma_34'] > df['sma_34'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['sma_34_diff_1h'] = df['sma_34'] - df['sma_34'].shift(60) if len(df) >= 60 else 0
    
    # Stochastic тренды
    df['stoch_trend_1h'] = (df['stoch'] > df['stoch'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['stoch_diff_1h'] = df['stoch'] - df['stoch'].shift(60) if len(df) >= 60 else 0
    
    # ADX тренды
    df['adx_trend_1h'] = (df['adx'] > df['adx'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['adx_diff_1h'] = df['adx'] - df['adx'].shift(60) if len(df) >= 60 else 0
    
    # Bollinger Bands тренды
    df['bb_width_trend_1h'] = (df['bb_width'] > df['bb_width'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['bb_width_diff_1h'] = df['bb_width'] - df['bb_width'].shift(60) if len(df) >= 60 else 0
    
    # ATR тренды
    df['atr_trend_1h'] = (df['atr'] > df['atr'].shift(60)).astype(int) if len(df) >= 60 else 0
    df['atr_diff_1h'] = df['atr'] - df['atr'].shift(60) if len(df) >= 60 else 0
    
    # ============================================================
    # Статистические фичи
    # ============================================================
    
    from scipy.stats import skew, kurtosis
    
    # Price statistics
    df['price_std_1h'] = df['close'].rolling(window=60).std() if len(df) >= 60 else df['close'].std()
    df['price_mean_1h'] = df['close'].rolling(window=60).mean() if len(df) >= 60 else df['close'].mean()
    
    # Skew и kurtosis
    if len(df) >= 60:
        df['price_skew_1h'] = df['close'].rolling(window=60).apply(lambda x: skew(x.dropna()), raw=False)
        df['price_kurtosis_1h'] = df['close'].rolling(window=60).apply(lambda x: kurtosis(x.dropna()), raw=False)
    else:
        df['price_skew_1h'] = 0
        df['price_kurtosis_1h'] = 0
    
    # Price changes на разных окнах
    df['price_change_1h'] = (df['close'] - df['close'].shift(60)) / df['close'].shift(60) if len(df) >= 60 else 0
    df['price_change_30min'] = (df['close'] - df['close'].shift(30)) / df['close'].shift(30) if len(df) >= 30 else 0
    df['price_change_15min'] = (df['close'] - df['close'].shift(15)) / df['close'].shift(15) if len(df) >= 15 else 0
    
    # Range на разных окнах
    df['range_1h'] = df['high'].rolling(window=60).max() - df['low'].rolling(window=60).min() if len(df) >= 60 else df['range']
    df['range_30min'] = df['high'].rolling(window=30).max() - df['low'].rolling(window=30).min() if len(df) >= 30 else df['range']
    df['trend_1h'] = (df['close'] > df['close'].shift(60)).astype(int) if len(df) >= 60 else 0
    
    # Свечные паттерны (counts)
    df['cdl_doji_count_1h'] = df['cdl_doji'].rolling(window=60).sum() if len(df) >= 60 else df['cdl_doji']
    df['cdl_engulfing_count_1h'] = df['cdl_engulfing'].rolling(window=60).sum() if len(df) >= 60 else df['cdl_engulfing']
    
    # Лаговые цены
    for lag in [1, 5, 10, 30, 60]:
        if len(df) >= lag:
            df[f'close_lag_{lag}'] = df['close'].shift(lag)
            df[f'open_lag_{lag}'] = df['open'].shift(lag)
        else:
            df[f'close_lag_{lag}'] = df['close']
            df[f'open_lag_{lag}'] = df['open']
    
    # ============================================================
    # Мультитаймфреймные фичи (будут добавлены позже через multi_tf.py)
    # ============================================================
    
    # Заполнение пропусков
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].ffill().bfill().fillna(0)
    
    logger.info(f"Сгенерировано фичей Stage 2: {len([c for c in df.columns if c not in ['open', 'high', 'low', 'close', 'volume']])}")
    
    return df

