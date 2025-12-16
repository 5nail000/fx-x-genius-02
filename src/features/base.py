"""Базовые индикаторы для генерации фичей."""

import pandas as pd
import numpy as np
import ta
import talib
import logging
from scipy.stats import skew, kurtosis

logger = logging.getLogger(__name__)


def calculate_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Рассчитывает Average True Range (ATR).
    
    Args:
        df: DataFrame с колонками high, low, close
        window: Окно для расчета
    
    Returns:
        Series с ATR
    """
    # True Range = max(high-low, abs(high-prev_close), abs(low-prev_close))
    tr = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        )
    )
    # ATR = скользящее среднее True Range
    atr = tr.rolling(window=window).mean()
    return atr


def generate_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Генерирует базовые технические индикаторы.
    
    Args:
        df: DataFrame с колонками open, high, low, close, volume
    
    Returns:
        DataFrame с добавленными базовыми фичами
    """
    df = df.copy()
    
    # ATR
    df['atr'] = calculate_atr(df, window=14)
    df['atr_5'] = calculate_atr(df, window=5)
    
    # RSI
    df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
    df['rsi_diff'] = df['rsi'].diff()
    
    # MACD
    macd_obj = ta.trend.MACD(df['close'], window_fast=6, window_slow=13, window_sign=9)
    df['macd'] = macd_obj.macd_diff()
    df['macd_signal'] = macd_obj.macd_signal()
    
    # EMA
    df['ema_13'] = ta.trend.EMAIndicator(df['close'], window=13).ema_indicator()
    df['ema_34'] = ta.trend.EMAIndicator(df['close'], window=34).ema_indicator()
    df['ema_crossover'] = (df['ema_13'] > df['ema_34']).astype(int)
    
    # SMA
    df['sma_13'] = df['close'].rolling(window=13).mean()
    df['sma_34'] = df['close'].rolling(window=34).mean()
    df['sma_crossover'] = (df['sma_13'] > df['sma_34']).astype(int)
    
    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df['close'], window=20)
    df['bb_width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()
    df['bb_upper'] = bb.bollinger_hband()
    df['bb_lower'] = bb.bollinger_lband()
    df['bb_middle'] = bb.bollinger_mavg()
    
    # ADX
    df['adx'] = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14).adx()
    
    # Stochastic
    df['stoch'] = ta.momentum.StochasticOscillator(
        df['high'], df['low'], df['close'], window=14
    ).stoch()
    
    # Range
    df['range'] = df['high'] - df['low']
    df['range_ma'] = df['range'].rolling(window=20).mean()
    
    # Volatility
    df['volatility_std'] = df['close'].rolling(window=20).std()
    
    # Price changes
    df['price_change'] = df['close'].pct_change()
    df['price_change_abs'] = abs(df['price_change'])
    
    # Body to range ratio
    df['body'] = abs(df['close'] - df['open'])
    df['body_to_range'] = df['body'] / (df['range'] + 1e-10)
    
    # Свечные паттерны
    df['cdl_doji'] = talib.CDLDOJI(df['open'], df['high'], df['low'], df['close']) / 100
    df['cdl_engulfing'] = talib.CDLENGULFING(df['open'], df['high'], df['low'], df['close']) / 100
    df['cdl_hammer'] = talib.CDLHAMMER(df['open'], df['high'], df['low'], df['close']) / 100
    df['cdl_shooting_star'] = talib.CDLSHOOTINGSTAR(df['open'], df['high'], df['low'], df['close']) / 100
    
    # Временные фичи
    if isinstance(df.index, pd.DatetimeIndex):
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
    
    logger.info(f"Сгенерировано базовых фичей: {len([c for c in df.columns if c not in ['open', 'high', 'low', 'close', 'volume']])}")
    
    return df

