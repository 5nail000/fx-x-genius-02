"""Фичи для Stage 1 - Market Activity Detector.

Stage 1 определяет наличие торгового сигнала (выход из тишины).
Всего ~35-37 фичи: дешёвые, устойчивые, легко портируются в MQL5.

Включает:
- Range quantile-based фичи (P90 для экстремальности диапазона)
- Relative volatility фичи (адаптивные к режиму рынка)
- Percentile-based фичи (нормализация)
- ATR 15m to 1d ratio (отношение к дневной норме)
- Z-Score ATR 15m (отклонение от недавней истории)
- Efficiency ratio (разделение volatility и direction)
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional

from .base import generate_base_features, calculate_atr

logger = logging.getLogger(__name__)


def generate_stage1_features(df: pd.DataFrame, exclude_features: Optional[list] = None) -> pd.DataFrame:
    """
    Генерирует фичи для Stage 1 - Market Activity Detector.
    
    Target: 0 = silence, 1 = potential_signal
    
    Feature Groups:
    A. Volatility & Range (Base) - базовые ATR и range фичи
    A0. Range Quantile-based Features - экстремальность диапазона (P90)
    A1. Relative Volatility - ATR относительно rolling median/mean (адаптивные к режиму)
    A2. Percentile-based Volatility - нормализация ATR через percentile
    A3. ATR 15m to 1d Ratio - отношение ATR 15m к ATR 1d (дневная норма)
    A4. Z-Score ATR 15m - отклонение ATR 15m от недавней истории (window=200)
    B. Acceleration & Anomaly - ускорение и аномалии
    F. Micro-Momentum - микро-тренды и направление
    F1. Efficiency Ratio - эффективность движения (направленное vs общее)
    F2. Volatility vs Direction Alignment - совпадение volatility и direction
    G. Regime Shift - смена режима волатильности
    E. Expert / Composite Flags - композитные флаги
    
    Всего ~35-37 фичи (было ~32-34).
    
    Args:
        df: DataFrame с колонками open, high, low, close, volume
        exclude_features: Список фичей для исключения (опционально)
    
    Returns:
        DataFrame с фичами Stage 1
    """
    df = df.copy()
    
    # Сначала генерируем базовые фичи
    df = generate_base_features(df)
    
    # ============================================================
    # A. Volatility & Range (Base)
    # ============================================================
    
    # ATR на разных окнах
    df['atr_5m'] = calculate_atr(df, window=5)
    df['atr_15m'] = calculate_atr(df, window=15)
    df['atr_1h'] = calculate_atr(df, window=60) if len(df) >= 60 else pd.Series(np.nan, index=df.index)
    df['atr_1d'] = calculate_atr(df, window=1440) if len(df) >= 1440 else pd.Series(np.nan, index=df.index)
    
    # ATR ratios
    df['atr_ratio_5m_15m'] = df['atr_5m'] / (df['atr_15m'] + 1e-10)
    df['atr_ratio_15m_1h'] = df['atr_15m'] / (df['atr_1h'] + 1e-10)
    
    # Range на разных окнах
    df['range_5m'] = df['high'].rolling(window=5).max() - df['low'].rolling(window=5).min()
    df['range_15m'] = df['high'].rolling(window=15).max() - df['low'].rolling(window=15).min()
    
    # ============================================================
    # A0. Range Quantile-based Features (экстремальность диапазона)
    # ============================================================
    
    # Rolling quantile для range_5m за 1 день (1440 минут для M1)
    # Используем shift(1) для избежания leakage (критично!)
    # range_5m_p90_1d = P90(range_5m за последние 24 часа)
    if len(df) >= 1440:
        # shift(1) - обязательно! Иначе будет leakage
        range_5m_p90_1d = df['range_5m'].shift(1).rolling(window=1440).quantile(0.9)
        df['range_5m_p90_1d'] = range_5m_p90_1d
        
        # Отношение текущего range к P90 (показывает экстремальность)
        # < 0.7 → сжатие, ≈ 1.0 → граница активности, > 1.3 → импульс/breakout
        df['range_5m_to_p90_1d'] = df['range_5m'] / (range_5m_p90_1d + 1e-10)
        
        # Флаг превышения P90 (сильный сигнал для Stage 1)
        df['range_5m_gt_p90_1d'] = (df['range_5m'] > range_5m_p90_1d).astype(int)
    else:
        # Если данных меньше дня, используем доступное окно
        if len(df) >= 288:  # Минимум 288 баров (примерно 5 часов для M1)
            range_5m_p90_1d = df['range_5m'].shift(1).rolling(window=len(df)).quantile(0.9)
            df['range_5m_p90_1d'] = range_5m_p90_1d
            df['range_5m_to_p90_1d'] = df['range_5m'] / (range_5m_p90_1d + 1e-10)
            df['range_5m_gt_p90_1d'] = (df['range_5m'] > range_5m_p90_1d).astype(int)
        else:
            # Недостаточно данных
            df['range_5m_p90_1d'] = df['range_5m'].median() if len(df) > 0 else 0.0
            df['range_5m_to_p90_1d'] = 1.0
            df['range_5m_gt_p90_1d'] = 0
    
    # Range ratios
    df['range_ratio_5m_15m'] = df['range_5m'] / (df['range_15m'] + 1e-10)
    df['range_ratio_15m_1h'] = df['range_15m'] / (df['high'].rolling(window=60).max() - df['low'].rolling(window=60).min() + 1e-10)
    
    # Volatility std
    df['volatility_std_5m'] = df['close'].rolling(window=5).std()
    df['volatility_std_15m'] = df['close'].rolling(window=15).std()
    
    # ============================================================
    # A1. Relative Volatility (адаптивные к режиму)
    # ============================================================
    
    # ATR относительно rolling median/mean (адаптивный к режиму)
    # 1 день = 1440 минут (M1), 4 часа = 240 минут
    if len(df) >= 240:
        # ATR относительно 4-часового среднего
        atr_5m_mean_4h = df['atr_5m'].rolling(window=240).mean()
        df['atr_5m_rel_4h'] = df['atr_5m'] / (atr_5m_mean_4h + 1e-10)
    else:
        df['atr_5m_rel_4h'] = 1.0
    
    if len(df) >= 1440:
        # ATR относительно 1-дневного медиана (более устойчив к выбросам)
        atr_5m_median_1d = df['atr_5m'].rolling(window=1440).median()
        df['atr_5m_rel_1d'] = df['atr_5m'] / (atr_5m_median_1d + 1e-10)
        
        atr_15m_median_1d = df['atr_15m'].rolling(window=1440).median()
        df['atr_15m_rel_1d'] = df['atr_15m'] / (atr_15m_median_1d + 1e-10)
    else:
        df['atr_5m_rel_1d'] = 1.0
        df['atr_15m_rel_1d'] = 1.0
    
    # ============================================================
    # A2. Percentile-based Volatility (нормализация)
    # ============================================================
    
    # ATR percentile в окне (0-1, где 0 = минимум, 1 = максимум)
    # Используем упрощенный подход через сравнение с квантилями для производительности
    if len(df) >= 60:
        # Percentile за 1 час (60 минут)
        # Используем квантили для приблизительной оценки percentile
        rolling_60 = df['atr_5m'].rolling(window=60)
        atr_min_1h = rolling_60.min()
        atr_max_1h = rolling_60.max()
        atr_median_1h = rolling_60.quantile(0.50)
        
        # Упрощенный percentile: интерполяция между min, median, max
        df['atr_5m_pct_1h'] = np.where(
            df['atr_5m'] <= atr_median_1h,
            # Ниже медианы: 0 до 0.5
            0.5 * (df['atr_5m'] - atr_min_1h) / (atr_median_1h - atr_min_1h + 1e-10),
            # Выше медианы: 0.5 до 1.0
            0.5 + 0.5 * (df['atr_5m'] - atr_median_1h) / (atr_max_1h - atr_median_1h + 1e-10)
        )
        df['atr_5m_pct_1h'] = np.clip(df['atr_5m_pct_1h'], 0, 1)
    else:
        df['atr_5m_pct_1h'] = 0.5
    
    if len(df) >= 1440:
        # Percentile за 1 день (1440 минут)
        rolling_1440_5m = df['atr_5m'].rolling(window=1440)
        rolling_1440_15m = df['atr_15m'].rolling(window=1440)
        
        atr_5m_min_1d = rolling_1440_5m.min()
        atr_5m_max_1d = rolling_1440_5m.max()
        atr_5m_median_1d = rolling_1440_5m.quantile(0.50)
        
        atr_15m_min_1d = rolling_1440_15m.min()
        atr_15m_max_1d = rolling_1440_15m.max()
        atr_15m_median_1d = rolling_1440_15m.quantile(0.50)
        
        # Percentile через интерполяцию
        df['atr_5m_pct_1d'] = np.where(
            df['atr_5m'] <= atr_5m_median_1d,
            0.5 * (df['atr_5m'] - atr_5m_min_1d) / (atr_5m_median_1d - atr_5m_min_1d + 1e-10),
            0.5 + 0.5 * (df['atr_5m'] - atr_5m_median_1d) / (atr_5m_max_1d - atr_5m_median_1d + 1e-10)
        )
        df['atr_5m_pct_1d'] = np.clip(df['atr_5m_pct_1d'], 0, 1)
        
        df['atr_15m_pct_1d_percentile'] = np.where(
            df['atr_15m'] <= atr_15m_median_1d,
            0.5 * (df['atr_15m'] - atr_15m_min_1d) / (atr_15m_median_1d - atr_15m_min_1d + 1e-10),
            0.5 + 0.5 * (df['atr_15m'] - atr_15m_median_1d) / (atr_15m_max_1d - atr_15m_median_1d + 1e-10)
        )
        df['atr_15m_pct_1d_percentile'] = np.clip(df['atr_15m_pct_1d_percentile'], 0, 1)
    else:
        df['atr_5m_pct_1d'] = 0.5
        df['atr_15m_pct_1d_percentile'] = 0.5
    
    # ============================================================
    # A3. ATR 15m to 1d Ratio (отношение к дневной норме)
    # ============================================================
    
    # atr_15m_pct_1d = atr_15m / atr_1d
    # Показывает, насколько текущая волатильность выше/ниже дневной нормы
    if len(df) >= 1440:
        df['atr_15m_pct_1d'] = df['atr_15m'] / (df['atr_1d'] + 1e-10)
    else:
        df['atr_15m_pct_1d'] = 1.0  # По умолчанию нормальный режим
    
    # ============================================================
    # A4. Z-Score ATR 15m (отклонение от недавней истории)
    # ============================================================
    
    # zscore_atr_15m = (atr_15m - mean(atr_15m, 200)) / std(atr_15m, 200)
    # Показывает, насколько текущий ATR отклоняется от своей недавней истории
    if len(df) >= 200:
        atr_15m_mean_200 = df['atr_15m'].rolling(window=200).mean()
        atr_15m_std_200 = df['atr_15m'].rolling(window=200).std()
        df['zscore_atr_15m'] = (df['atr_15m'] - atr_15m_mean_200) / (atr_15m_std_200 + 1e-10)
        # Ограничиваем экстремальные значения для стабильности
        df['zscore_atr_15m'] = df['zscore_atr_15m'].clip(-5, 5)
    else:
        df['zscore_atr_15m'] = 0.0  # По умолчанию нормальный режим (z-score = 0)
    
    # ============================================================
    # B. Acceleration & Anomaly
    # ============================================================
    
    # ATR differences
    df['atr_diff_5m_15m'] = df['atr_5m'] - df['atr_15m']
    df['atr_diff_15m_1h'] = df['atr_15m'] - df['atr_1h']
    
    # Volatility spike
    volatility_5m_mean = df['volatility_std_5m'].rolling(window=100).mean()
    volatility_1h_mean = df['volatility_std_5m'].rolling(window=1440).mean() if len(df) >= 1440 else pd.Series(np.nan, index=df.index)
    df['volatility_spike_5m_1h'] = (df['volatility_std_5m'] > volatility_5m_mean * 1.5).astype(int)
    
    # Price gap
    df['price_gap_5m'] = abs(df['close'] - df['close'].shift(5))
    
    # Price change std
    df['price_change_std_5m'] = df['close'].pct_change().rolling(window=5).std()
    
    # Extreme candle flag
    range_ma = df['range'].rolling(window=20).mean()
    df['extreme_candle_flag'] = (df['range'] > range_ma * 2).astype(int)
    
    # Range spike flag
    df['range_spike_flag'] = (df['range'] > df['range'].rolling(window=20).quantile(0.9)).astype(int)
    
    # ============================================================
    # F. Micro-Momentum & Direction
    # ============================================================
    
    # Micro trend: сумма sign(close - open) за последние 3-5 свечей
    body_direction = np.sign(df['close'] - df['open'])
    df['micro_trend_3'] = body_direction.rolling(window=3).sum()
    df['micro_trend_5m'] = body_direction.rolling(window=5).sum()
    
    # Body to range ratio: abs(close - open) / (high - low), усреднение за 3 свечи
    df['body_to_range_ratio'] = df['body'] / (df['range'] + 1e-10)
    df['body_to_range_ratio_5m'] = df['body_to_range_ratio'].rolling(window=3).mean()
    
    # Consecutive body direction: количество подряд свечей одного знака (capped 0-3)
    df['body_direction'] = body_direction
    df['consecutive_body_direction'] = (
        (df['body_direction'] == df['body_direction'].shift(1))
        .astype(int)
        .groupby((df['body_direction'] != df['body_direction'].shift(1)).cumsum())
        .cumsum()
        .clip(0, 3)
    )
    
    # ============================================================
    # F1. Efficiency Ratio (направленное движение vs общее движение)
    # ============================================================
    
    # Efficiency Ratio = направленное движение / общее движение
    # Показывает, насколько эффективно движение (1.0 = идеально направленное, 0.0 = хаотичное)
    if len(df) >= 5:
        # Направленное движение за 5 минут
        directional_move_5m = abs(df['close'] - df['close'].shift(5))
        # Общее движение (сумма абсолютных изменений)
        total_move_5m = df['close'].diff().abs().rolling(window=5).sum()
        df['efficiency_ratio_5m'] = directional_move_5m / (total_move_5m + 1e-10)
        df['efficiency_ratio_5m'] = df['efficiency_ratio_5m'].clip(0, 1)  # Ограничиваем 0-1
    else:
        df['efficiency_ratio_5m'] = 0.5
    
    if len(df) >= 15:
        # Направленное движение за 15 минут
        directional_move_15m = abs(df['close'] - df['close'].shift(15))
        # Общее движение
        total_move_15m = df['close'].diff().abs().rolling(window=15).sum()
        df['efficiency_ratio_15m'] = directional_move_15m / (total_move_15m + 1e-10)
        df['efficiency_ratio_15m'] = df['efficiency_ratio_15m'].clip(0, 1)
    else:
        df['efficiency_ratio_15m'] = 0.5
    
    # ============================================================
    # F2. Volatility vs Direction Alignment
    # ============================================================
    
    # Флаг: волатильность растет И есть направленное движение
    # Это помогает отличить организованное движение от хаотичного
    if len(df) >= 5:
        atr_5m_growing = (df['atr_5m'] > df['atr_5m'].shift(1)).astype(int)
        has_direction = (abs(df['micro_trend_5m']) >= 2).astype(int)  # Есть четкое направление
        df['volatility_direction_alignment'] = (atr_5m_growing & has_direction).astype(int)
    else:
        df['volatility_direction_alignment'] = 0
    
    # ============================================================
    # G. Regime Shift
    # ============================================================
    
    # Volatility regime shift: volatility_std_5m > quantile(75%) и volatility_std_15m < quantile(50%)
    if len(df) >= 100:
        vol_5m_q75 = df['volatility_std_5m'].rolling(window=100).quantile(0.75)
        vol_15m_q50 = df['volatility_std_15m'].rolling(window=100).quantile(0.50)
        df['volatility_regime_shift'] = (
            (df['volatility_std_5m'] > vol_5m_q75) & 
            (df['volatility_std_15m'] < vol_15m_q50)
        ).astype(int)
    else:
        df['volatility_regime_shift'] = 0
    
    # ============================================================
    # E. Expert / Composite Flags
    # ============================================================
    
    # Minor class candidate (низкая волатильность)
    if len(df) >= 20:
        low_vol_threshold = df['volatility_std_5m'].rolling(window=100).quantile(0.25) if len(df) >= 100 else df['volatility_std_5m'].quantile(0.25)
        df['low_volatility_flag'] = (df['volatility_std_5m'] < low_vol_threshold).astype(int)
    else:
        df['low_volatility_flag'] = 0
    
    # Minor class candidate (композитный флаг)
    df['minor_class_candidate'] = (
        (df['low_volatility_flag'] == 1) | 
        (df['range'] < df['range'].rolling(window=20).quantile(0.25))
    ).astype(int)
    
    # Заполнение пропусков
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].ffill().bfill().fillna(0)
    
    # Выбираем только фичи Stage 1
    stage1_features = [
        # A. Volatility & Range (Base)
        'atr_5m', 'atr_15m', 'atr_1h',
        'atr_ratio_5m_15m', 'atr_ratio_15m_1h',
        'range_5m', 'range_15m',
        'range_ratio_5m_15m', 'range_ratio_15m_1h',
        # A0. Range Quantile-based Features (экстремальность диапазона)
        'range_5m_p90_1d', 'range_5m_to_p90_1d', 'range_5m_gt_p90_1d',
        'volatility_std_5m', 'volatility_std_15m',
        # A1. Relative Volatility (адаптивные к режиму)
        'atr_5m_rel_4h', 'atr_5m_rel_1d', 'atr_15m_rel_1d',
        # A2. Percentile-based Volatility (нормализация)
        'atr_5m_pct_1h', 'atr_5m_pct_1d', 'atr_15m_pct_1d_percentile',
        # A3. ATR 15m to 1d Ratio (отношение к дневной норме)
        'atr_15m_pct_1d',
        # A4. Z-Score ATR 15m (отклонение от недавней истории)
        'zscore_atr_15m',
        # B. Acceleration & Anomaly
        'atr_diff_5m_15m', 'atr_diff_15m_1h',
        'volatility_spike_5m_1h',
        'price_gap_5m',
        'price_change_std_5m',
        'extreme_candle_flag', 'range_spike_flag',
        # F. Micro-Momentum
        'micro_trend_5m',
        'body_to_range_ratio_5m',
        'consecutive_body_direction',
        # F1. Efficiency Ratio (direction)
        'efficiency_ratio_5m', 'efficiency_ratio_15m',
        # F2. Volatility vs Direction Alignment
        'volatility_direction_alignment',
        # G. Regime Shift
        'volatility_regime_shift',
        # E. Expert / Composite Flags
        'minor_class_candidate',
        'low_volatility_flag'
    ]
    
    # Исключаем указанные фичи
    if exclude_features:
        exclude_features = [f.strip() for f in exclude_features if f.strip()]  # Убираем пробелы
        stage1_features = [f for f in stage1_features if f not in exclude_features]
        logger.info(f"Исключено фичей: {exclude_features}")
        logger.info(f"Осталось фичей после исключения: {len(stage1_features)}")
    
    # Проверяем наличие всех фичей
    available_features = [f for f in stage1_features if f in df.columns]
    missing_features = [f for f in stage1_features if f not in df.columns]
    
    if missing_features:
        logger.warning(f"Отсутствуют фичи Stage 1: {missing_features}")
    
    logger.info(f"Сгенерировано фичей Stage 1: {len(available_features)}")
    
    # Возвращаем исходные колонки + фичи Stage 1
    result_cols = ['open', 'high', 'low', 'close', 'volume'] + available_features
    result_cols = [c for c in result_cols if c in df.columns]
    
    return df[result_cols]

