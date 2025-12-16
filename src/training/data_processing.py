"""Обработка данных для обучения: балансировка, разделение."""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional
from collections import Counter

logger = logging.getLogger(__name__)


def split_data_time_series(
    df: pd.DataFrame,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    cal_split: float = 0.1
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Разделяет данные на train/validation/test/calibration по времени.
    
    Важно: не перемешивает данные, сохраняет временной порядок.
    cal_split - доля от train для калибровки (10% от train)
    
    Args:
        df: DataFrame с данными
        train_split: Доля для обучения
        val_split: Доля для валидации
        test_split: Доля для тестирования
        cal_split: Доля от train для калибровки
    
    Returns:
        Tuple (train_df, cal_df, val_df, test_df)
    """
    total_len = len(df)
    train_end = int(total_len * train_split)
    val_end = int(total_len * (train_split + val_split))
    
    # Разделяем train на train и calibration
    train_len = train_end
    cal_len = int(train_len * cal_split)
    train_len = train_len - cal_len
    
    train_df = df.iloc[:train_len].copy()
    cal_df = df.iloc[train_len:train_len + cal_len].copy()
    val_df = df.iloc[train_len + cal_len:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    logger.info(f"Data split - Train: {len(train_df)} ({train_df.index[0] if len(train_df) > 0 else 'N/A'} to {train_df.index[-1] if len(train_df) > 0 else 'N/A'})")
    logger.info(f"Data split - Calibration: {len(cal_df)} ({cal_df.index[0] if len(cal_df) > 0 else 'N/A'} to {cal_df.index[-1] if len(cal_df) > 0 else 'N/A'})")
    logger.info(f"Data split - Validation: {len(val_df)} ({val_df.index[0] if len(val_df) > 0 else 'N/A'} to {val_df.index[-1] if len(val_df) > 0 else 'N/A'})")
    logger.info(f"Data split - Test: {len(test_df)} ({test_df.index[0] if len(test_df) > 0 else 'N/A'} to {test_df.index[-1] if len(test_df) > 0 else 'N/A'})")
    
    return train_df, cal_df, val_df, test_df


def apply_undersampling(
    X: pd.DataFrame,
    y: pd.Series,
    target_size: int
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Применяет undersampling для балансировки классов.
    
    Args:
        X: Признаки
        y: Лейблы
        target_size: Целевой размер для каждого класса
    
    Returns:
        Tuple (X_balanced, y_balanced)
    """
    logger.info(f"Применение undersampling: target_size={target_size}")
    logger.info(f"Исходное распределение классов: {Counter(y)}")
    
    balanced_X = []
    balanced_y = []
    
    for class_id in y.unique():
        class_mask = y == class_id
        class_X = X[class_mask]
        class_y = y[class_mask]
        
        if len(class_X) > target_size:
            # Случайная выборка
            sampled = class_X.sample(n=target_size, random_state=42)
            balanced_X.append(sampled)
            balanced_y.append(class_y.loc[sampled.index])
        else:
            # Берем все
            balanced_X.append(class_X)
            balanced_y.append(class_y)
    
    X_balanced = pd.concat(balanced_X, ignore_index=True)
    y_balanced = pd.concat(balanced_y, ignore_index=True)
    
    logger.info(f"После undersampling: {Counter(y_balanced)}")
    
    return X_balanced, y_balanced


def apply_smote(
    X: pd.DataFrame,
    y: pd.Series,
    k_neighbors: int = 5,
    random_state: int = 42,
    balance_ratio: float = 1.5
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Применяет SMOTE для балансировки классов.
    
    Args:
        X: Признаки
        y: Лейблы
        k_neighbors: Количество соседей для SMOTE
        random_state: Random state
        balance_ratio: Множитель для балансировки
    
    Returns:
        Tuple (X_balanced, y_balanced)
    """
    try:
        from imblearn.over_sampling import SMOTE
        
        logger.info("Применение SMOTE для балансировки классов...")
        logger.info(f"Исходное распределение: {Counter(y)}")
        
        counter = Counter(y)
        most_common_class = counter.most_common(1)[0][0]
        most_common_count = counter[most_common_class]
        
        sampling_strategy = {}
        for class_id, count in counter.items():
            if class_id != most_common_class:
                if balance_ratio and balance_ratio > 0:
                    target_count = int(count * balance_ratio)
                    target_count = min(target_count, most_common_count)
                    sampling_strategy[class_id] = target_count
        
        if not sampling_strategy:
            logger.info("Нет минорных классов для SMOTE")
            return X, y
        
        # Конвертируем в numpy ДО создания SMOTE для полной совместимости с новыми версиями sklearn
        X_numpy = X.values if isinstance(X, pd.DataFrame) else X
        y_numpy = y.values if isinstance(y, pd.Series) else y
        
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state
        )
        
        X_balanced, y_balanced = smote.fit_resample(X_numpy, y_numpy)
        
        # Конвертируем обратно в DataFrame/Series
        if isinstance(X, pd.DataFrame):
            X_balanced = pd.DataFrame(
                X_balanced,
                columns=X.columns,
                index=pd.RangeIndex(len(X_balanced))
            )
        if isinstance(y, pd.Series):
            y_balanced = pd.Series(y_balanced, index=X_balanced.index)
        
        logger.info(f"После SMOTE: {Counter(y_balanced)}")
        return X_balanced, y_balanced
        
    except ImportError:
        logger.error("imbalanced-learn не установлен. Установите: pip install imbalanced-learn")
        return X, y
    except Exception as e:
        logger.error(f"Ошибка применения SMOTE: {str(e)}")
        return X, y


def apply_combined_balancing(
    X: pd.DataFrame,
    y: pd.Series,
    target_size: int,
    exclude_from_smote: Optional[list] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Применяет комбинированный подход: undersampling для больших классов, SMOTE для малых.
    
    Args:
        X: Признаки
        y: Лейблы
        target_size: Целевой размер для каждого класса
        exclude_from_smote: Классы, исключаемые из SMOTE (только undersampling)
    
    Returns:
        Tuple (X_balanced, y_balanced)
    """
    if exclude_from_smote is None:
        exclude_from_smote = []
    
    logger.info(f"Применение комбинированной балансировки: target_size={target_size}")
    logger.info(f"Исходное распределение: {Counter(y)}")
    
    balanced_X = []
    balanced_y = []
    
    for class_id in y.unique():
        class_mask = y == class_id
        class_X = X[class_mask]
        class_y = y[class_mask]
        
        if len(class_X) > target_size:
            # Undersampling для больших классов
            sampled = class_X.sample(n=target_size, random_state=42)
            balanced_X.append(sampled)
            balanced_y.append(class_y.loc[sampled.index])
        elif len(class_X) < target_size and class_id not in exclude_from_smote:
            # SMOTE для малых классов (если не исключен)
            try:
                from imblearn.over_sampling import SMOTE
                
                # Конвертируем в numpy ДО создания SMOTE для полной совместимости
                X_numpy = class_X.values if isinstance(class_X, pd.DataFrame) else class_X
                y_numpy = class_y.values if isinstance(class_y, pd.Series) else class_y
                
                # Проверяем, что достаточно образцов для SMOTE
                if len(X_numpy) < 2:
                    logger.warning(f"Класс {class_id} имеет слишком мало образцов ({len(X_numpy)}) для SMOTE, используем как есть")
                    balanced_X.append(class_X)
                    balanced_y.append(class_y)
                else:
                    smote = SMOTE(
                        sampling_strategy={class_id: target_size},
                        k_neighbors=min(5, len(X_numpy) - 1),
                        random_state=42
                    )
                    
                    X_resampled, y_resampled = smote.fit_resample(X_numpy, y_numpy)
                    
                    # Конвертируем обратно в DataFrame/Series
                    if isinstance(X, pd.DataFrame):
                        X_resampled = pd.DataFrame(
                            X_resampled,
                            columns=X.columns,
                            index=pd.RangeIndex(len(X_resampled))
                        )
                    if isinstance(class_y, pd.Series):
                        y_resampled = pd.Series(y_resampled, index=X_resampled.index)
                    
                    balanced_X.append(X_resampled)
                    balanced_y.append(y_resampled if isinstance(y_resampled, pd.Series) else pd.Series(y_resampled))
                    logger.info(f"Класс {class_id}: увеличен с {len(class_X)} до {len(X_resampled)} через SMOTE")
            except ImportError as e:
                logger.warning(f"imbalanced-learn не установлен или несовместим: {str(e)}, используем как есть")
                balanced_X.append(class_X)
                balanced_y.append(class_y)
            except Exception as e:
                logger.warning(f"Ошибка SMOTE для класса {class_id}: {str(e)}, используем как есть")
                import traceback
                logger.debug(f"Трассировка SMOTE ошибки:\n{traceback.format_exc()}")
                balanced_X.append(class_X)
                balanced_y.append(class_y)
        else:
            # Берем все как есть
            balanced_X.append(class_X)
            balanced_y.append(class_y)
    
    X_balanced = pd.concat(balanced_X, ignore_index=True)
    y_balanced = pd.concat(balanced_y, ignore_index=True)
    
    logger.info(f"После комбинированной балансировки: {Counter(y_balanced)}")
    
    return X_balanced, y_balanced


def apply_stage1_balancing(
    X: pd.DataFrame,
    y: pd.Series
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Балансировка для Stage 1: определяет target_size как минимальный размер класса,
    обрезает оба класса до этого размера (только undersampling).
    
    Args:
        X: Признаки
        y: Лейблы (должно быть 2 класса: 0 и 1)
    
    Returns:
        Tuple (X_balanced, y_balanced)
    """
    logger.info("Применение балансировки Stage 1 (по минимальному классу)...")
    logger.info(f"Исходное распределение: {Counter(y)}")
    
    # Определяем размеры классов
    class_counts = Counter(y)
    if len(class_counts) != 2:
        logger.warning(f"Ожидалось 2 класса, найдено {len(class_counts)}. Балансировка не применена.")
        return X, y
    
    # Определяем минимальный размер класса
    min_class_size = min(class_counts.values())
    logger.info(f"Минимальный размер класса: {min_class_size}")
    logger.info(f"Целевой размер для обоих классов: {min_class_size}")
    
    balanced_X = []
    balanced_y = []
    
    for class_id in sorted(class_counts.keys()):
        class_mask = y == class_id
        class_X = X[class_mask]
        class_y = y[class_mask]
        
        if len(class_X) > min_class_size:
            # Undersampling до минимального размера
            sampled = class_X.sample(n=min_class_size, random_state=42)
            balanced_X.append(sampled)
            balanced_y.append(class_y.loc[sampled.index])
            logger.info(f"Класс {class_id}: обрезан с {len(class_X)} до {min_class_size}")
        else:
            # Берем все
            balanced_X.append(class_X)
            balanced_y.append(class_y)
            logger.info(f"Класс {class_id}: оставлен как есть ({len(class_X)} образцов)")
    
    X_balanced = pd.concat(balanced_X, ignore_index=True)
    y_balanced = pd.concat(balanced_y, ignore_index=True)
    
    logger.info(f"После балансировки: {Counter(y_balanced)}")
    
    return X_balanced, y_balanced

