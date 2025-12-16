"""Генерация лейблов для обучения моделей."""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def generate_labels_stage1(
    df: pd.DataFrame,
    movement_threshold: float = 1.5,
    look_ahead: int = 20,
    min_movement_pips: float = 3.0
) -> pd.DataFrame:
    """
    Генерирует лейблы для Stage 1 - простое определение наличия движения.
    
    Stage 1 определяет только: есть ли движение (signal) или нет (silence).
    Не использует TP/SL логику - только проверка значимого движения цены.
    
    Лейблы:
    - 'signal': есть значимое движение цены в любую сторону
    - 'silence': нет значимого движения
    
    Args:
        df: DataFrame с колонками open, high, low, close
        movement_threshold: Множитель ATR для определения значимости движения
        look_ahead: Горизонт предсказания в минутах
        min_movement_pips: Минимальное движение в пипсах
    
    Returns:
        DataFrame с добавленной колонкой 'label'
    """
    df = df.copy()
    df['label'] = 'silence'  # По умолчанию
    
    # Расчет ATR
    df['tr'] = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        )
    )
    df['atr'] = df['tr'].rolling(window=14).mean()
    
    min_movement = min_movement_pips * 0.0001  # Конвертация пипсов для EURUSD
    
    logger.info(f"Генерация лейблов Stage 1: movement_threshold={movement_threshold}, look_ahead={look_ahead}, min_movement_pips={min_movement_pips}")
    
    for i in range(len(df) - look_ahead):
        close = df['close'].iloc[i]
        atr = df['atr'].iloc[i]
        
        if pd.notna(atr) and pd.notna(close):
            movement_distance = atr * movement_threshold
            
            if movement_distance < min_movement:
                continue
            
            # Проверяем движение в окне look_ahead
            future_high = df['high'].iloc[i:i+look_ahead].max()
            future_low = df['low'].iloc[i:i+look_ahead].min()
            
            max_move_up = future_high - close
            max_move_down = close - future_low
            
            # Сигнал = есть движение больше порога в любую сторону
            if max_move_up >= movement_distance or max_move_down >= movement_distance:
                df.loc[df.index[i], 'label'] = 'signal'
    
    # Статистика по лейблам
    label_counts = df['label'].value_counts()
    logger.info(f"Распределение лейблов Stage 1:\n{label_counts}")
    
    return df


def generate_labels_stage2(
    df: pd.DataFrame,
    atr_multiplier: float = 2.0,
    look_ahead: int = 30,
    min_pips: float = 10.0,
    fake_breakout_threshold: float = 0.7
) -> pd.DataFrame:
    """
    Генерирует лейблы для Stage 2 - детальная классификация типа сигнала.
    
    Лейблы:
    - 'long': движение вверх с подтверждением
    - 'short': движение вниз с подтверждением
    - 'fake_breakout': ложный пробой / stop-hunt (быстрое движение с откатом)
    - 'volatility_spike': всплеск волатильности без четкого направления
    - 'silence': нет значимого движения
    
    Args:
        df: DataFrame с колонками open, high, low, close
        atr_multiplier: Множитель ATR для определения значимости движения
        look_ahead: Горизонт предсказания в минутах
        min_pips: Минимальный порог движения в пипсах
        fake_breakout_threshold: Порог для определения fake breakout (отношение отката к движению)
    
    Returns:
        DataFrame с добавленной колонкой 'label'
    """
    df = df.copy()
    df['label'] = 'silence'  # По умолчанию
    
    # Расчет ATR
    df['tr'] = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        )
    )
    df['atr'] = df['tr'].rolling(window=14).mean()
    
    min_movement = min_pips * 0.0001  # Конвертация пипсов для EURUSD
    
    logger.info(f"Генерация лейблов Stage 2: atr_multiplier={atr_multiplier}, look_ahead={look_ahead}, min_pips={min_pips}, fake_breakout_threshold={fake_breakout_threshold}")
    
    for i in range(len(df) - look_ahead):
        close = df['close'].iloc[i]
        atr = df['atr'].iloc[i]
        
        if pd.notna(atr) and pd.notna(close):
            movement_distance = atr * atr_multiplier
            
            if movement_distance < min_movement:
                continue
            
            # Анализируем движение в окне look_ahead
            window_data = df.iloc[i:i+look_ahead]
            future_high = window_data['high'].max()
            future_low = window_data['low'].min()
            future_close = window_data['close'].iloc[-1]
            
            max_move_up = future_high - close
            max_move_down = close - future_low
            net_move = future_close - close
            
            # Определяем тип движения
            has_up_move = max_move_up >= movement_distance
            has_down_move = max_move_down >= movement_distance
            
            if not has_up_move and not has_down_move:
                # Нет значимого движения
                continue
            
            # Volatility spike: движение в обе стороны без четкого направления
            if has_up_move and has_down_move:
                # Оба движения значимы, проверяем направление
                if abs(net_move) < movement_distance * 0.3:  # Нет четкого направления
                    df.loc[df.index[i], 'label'] = 'volatility_spike'
                elif net_move > 0:
                    # Вверх, но был откат - проверяем на fake breakout
                    retracement = max_move_down / max_move_up if max_move_up > 0 else 0
                    if retracement > fake_breakout_threshold:
                        df.loc[df.index[i], 'label'] = 'fake_breakout'
                    else:
                        df.loc[df.index[i], 'label'] = 'long'
                else:
                    # Вниз, но был откат - проверяем на fake breakout
                    retracement = max_move_up / max_move_down if max_move_down > 0 else 0
                    if retracement > fake_breakout_threshold:
                        df.loc[df.index[i], 'label'] = 'fake_breakout'
                    else:
                        df.loc[df.index[i], 'label'] = 'short'
            elif has_up_move:
                # Движение вверх
                # Проверяем на fake breakout (быстрый рост с откатом)
                if max_move_down > 0:
                    retracement = max_move_down / max_move_up
                    if retracement > fake_breakout_threshold and net_move < movement_distance * 0.5:
                        df.loc[df.index[i], 'label'] = 'fake_breakout'
                    else:
                        df.loc[df.index[i], 'label'] = 'long'
                else:
                    df.loc[df.index[i], 'label'] = 'long'
            elif has_down_move:
                # Движение вниз
                # Проверяем на fake breakout (быстрое падение с откатом)
                if max_move_up > 0:
                    retracement = max_move_up / max_move_down
                    if retracement > fake_breakout_threshold and net_move > -movement_distance * 0.5:
                        df.loc[df.index[i], 'label'] = 'fake_breakout'
                    else:
                        df.loc[df.index[i], 'label'] = 'short'
                else:
                    df.loc[df.index[i], 'label'] = 'short'
    
    # Статистика по лейблам
    label_counts = df['label'].value_counts()
    logger.info(f"Распределение лейблов Stage 2:\n{label_counts}")
    
    return df


def generate_labels(
    df: pd.DataFrame,
    atr_multiplier: float = 5.0,
    look_ahead: int = 75,
    min_pips: float = 15.0
) -> pd.DataFrame:
    """
    Генерирует лейблы для обучения моделей.
    
    Лейблы:
    - 'long': TP достигнут раньше SL для long позиции
    - 'short': TP достигнут раньше SL для short позиции
    - 'long_sl': SL достигнут раньше TP для long позиции
    - 'short_sl': SL достигнут раньше TP для short позиции
    - 'both_sl': оба SL достигнуты раньше соответствующих TP
    - 'silence': ничего не произошло
    
    Args:
        df: DataFrame с колонками open, high, low, close
        atr_multiplier: Множитель ATR для расчета TP
        look_ahead: Горизонт предсказания в минутах
        min_pips: Минимальный порог TP в пипсах
    
    Returns:
        DataFrame с добавленной колонкой 'label'
    """
    df = df.copy()
    df['label'] = 'silence'  # По умолчанию
    
    # Правильный расчет ATR (Average True Range)
    # True Range = max(high-low, abs(high-prev_close), abs(low-prev_close))
    df['tr'] = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        )
    )
    # ATR = скользящее среднее True Range
    df['atr'] = df['tr'].rolling(window=14).mean()
    
    min_tp = min_pips * 0.0001  # Конвертация пипсов для EURUSD
    
    logger.info(f"Генерация лейблов: atr_multiplier={atr_multiplier}, look_ahead={look_ahead}, min_pips={min_pips}")
    
    for i in range(len(df) - look_ahead):
        close = df['close'].iloc[i]
        atr = df['atr'].iloc[i]
        
        if pd.notna(atr) and pd.notna(close):
            tp_distance = atr * atr_multiplier
            sl_distance = tp_distance / 2  # SL = TP / 2
            
            if tp_distance < min_tp:
                continue
            
            long_tp_level = close + tp_distance
            long_sl_level = close - sl_distance
            short_tp_level = close - tp_distance
            short_sl_level = close + sl_distance
            
            long_tp_time = look_ahead
            long_sl_time = look_ahead
            short_tp_time = look_ahead
            short_sl_time = look_ahead
            
            for j in range(i, i + look_ahead):
                high = df['high'].iloc[j]
                low = df['low'].iloc[j]
                
                if high >= long_tp_level and long_tp_time == look_ahead:
                    long_tp_time = j - i
                if low <= long_sl_level and long_sl_time == look_ahead:
                    long_sl_time = j - i
                if low <= short_tp_level and short_tp_time == look_ahead:
                    short_tp_time = j - i
                if high >= short_sl_level and short_sl_time == look_ahead:
                    short_sl_time = j - i
            
            # Упрощенные условия для генерации лейблов
            # Long: TP достигнут раньше SL
            if long_tp_time < long_sl_time and long_tp_time < look_ahead:
                df.loc[df.index[i], 'label'] = 'long'
            # Short: TP достигнут раньше SL
            elif short_tp_time < short_sl_time and short_tp_time < look_ahead:
                df.loc[df.index[i], 'label'] = 'short'
            # Long SL: SL достигнут раньше TP
            elif long_sl_time < long_tp_time and long_sl_time < look_ahead:
                df.loc[df.index[i], 'label'] = 'long_sl'
            # Short SL: SL достигнут раньше TP
            elif short_sl_time < short_tp_time and short_sl_time < look_ahead:
                df.loc[df.index[i], 'label'] = 'short_sl'
            # Both SL: оба SL достигнуты раньше соответствующих TP
            elif long_sl_time < long_tp_time and short_sl_time < short_tp_time:
                df.loc[df.index[i], 'label'] = 'both_sl'
            # Если ничего не произошло, остается 'silence'
    
    # Статистика по лейблам
    label_counts = df['label'].value_counts()
    logger.info(f"Распределение лейблов:\n{label_counts}")
    
    return df


def encode_labels_for_stage1(df: pd.DataFrame) -> pd.DataFrame:
    """
    Кодирует лейблы для Stage 1 (binary: silence vs signal).
    
    Args:
        df: DataFrame с колонкой 'label' (должна содержать 'silence' или 'signal')
    
    Returns:
        DataFrame с добавленной колонкой 'label_stage1'
    """
    df = df.copy()
    
    # Stage 1: 0 = silence, 1 = signal
    df['label_stage1'] = (df['label'] != 'silence').astype(int)
    
    logger.info(f"Stage 1 labels: silence={sum(df['label_stage1'] == 0)}, signal={sum(df['label_stage1'] == 1)}")
    
    return df


def encode_labels_for_stage2(df: pd.DataFrame) -> pd.DataFrame:
    """
    Кодирует лейблы для Stage 2 (multiclass: классификация типа сигнала).
    
    Классы:
    - 0: long
    - 1: short
    - 2: fake_breakout
    - 3: volatility_spike
    
    Args:
        df: DataFrame с колонкой 'label' (должна содержать: long, short, fake_breakout, volatility_spike)
    
    Returns:
        DataFrame с добавленной колонкой 'label_stage2' (только для signal строк, без silence)
    """
    df = df.copy()
    
    # Stage 2: маппинг классов
    label_map = {
        'long': 0,
        'short': 1,
        'fake_breakout': 2,
        'volatility_spike': 3
    }
    
    df['label_stage2'] = df['label'].map(label_map)
    
    # Фильтруем только signal строки (без silence)
    signal_df = df[df['label'] != 'silence'].copy()
    signal_df = signal_df[signal_df['label_stage2'].notna()].copy()
    
    logger.info(f"Stage 2 labels (только signal):\n{signal_df['label_stage2'].value_counts()}")
    
    return signal_df

