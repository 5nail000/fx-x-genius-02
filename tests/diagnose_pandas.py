#!/usr/bin/env python3
"""Быстрая диагностика проблемы с импортом pandas."""

import sys
import traceback
from pathlib import Path

# Обработка критических ошибок Windows
if sys.platform == 'win32':
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetErrorMode(0x0002)  # SEM_FAILCRITICALERRORS

# Добавляем корневую директорию проекта в путь
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logging import setup_logger

logger = setup_logger(log_level="INFO", log_to_file=False)

def diagnose_pandas():
    """Диагностика проблемы с pandas."""
    logger.info("="*60)
    logger.info("ДИАГНОСТИКА ПРОБЛЕМЫ С PANDAS")
    logger.info("="*60)
    
    # Шаг 1: Проверка Python
    logger.info("")
    logger.info("ШАГ 1: Проверка версии Python")
    logger.info(f"Python версия: {sys.version}")
    logger.info(f"Платформа: {sys.platform}")
    
    # Шаг 2: Проверка numpy
    logger.info("")
    logger.info("ШАГ 2: Проверка импорта numpy")
    try:
        import numpy as np
        logger.info(f"✓ numpy импортирован успешно, версия: {np.__version__}")
        logger.info(f"  Путь: {np.__file__}")
        
        # Тест работы
        arr = np.array([1, 2, 3])
        logger.info(f"✓ numpy работает: {arr.sum()}")
    except Exception as e:
        logger.error(f"✗ Ошибка импорта numpy: {e}")
        logger.error(f"  Трассировка:\n{traceback.format_exc()}")
        return False
    
    # Шаг 3: Проверка pandas
    logger.info("")
    logger.info("ШАГ 3: Проверка импорта pandas")
    try:
        import pandas as pd
        logger.info(f"✓ pandas импортирован успешно, версия: {pd.__version__}")
        logger.info(f"  Путь: {pd.__file__}")
        
        # Тест работы
        df = pd.DataFrame({'test': [1, 2, 3]})
        result = df['test'].sum()
        logger.info(f"✓ pandas работает: DataFrame создан, сумма = {result}")
    except SystemError as e:
        logger.error("="*60)
        logger.error("✗ КРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА при импорте pandas!")
        logger.error("="*60)
        logger.error(f"Ошибка: {e}")
        logger.error(f"Тип: {type(e).__name__}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        logger.error("")
        logger.error("Возможные решения:")
        logger.error("1. Переустановите pandas: pip uninstall pandas && pip install pandas")
        logger.error("2. Переустановите numpy: pip uninstall numpy && pip install numpy")
        logger.error("3. Проверьте совместимость версий pandas и numpy")
        logger.error("4. Убедитесь, что pandas импортируется ДО MetaTrader5")
        return False
    except OSError as e:
        logger.error("="*60)
        logger.error("✗ КРИТИЧЕСКАЯ ОШИБКА ОС при импорте pandas!")
        logger.error("="*60)
        logger.error(f"Ошибка: {e}")
        logger.error(f"Тип: {type(e).__name__}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        logger.error("")
        logger.error("Возможные причины:")
        logger.error("1. Конфликт DLL библиотек")
        logger.error("2. Поврежденные установки библиотек")
        logger.error("3. Конфликт с системными библиотеками Windows")
        return False
    except Exception as e:
        logger.error(f"✗ Ошибка импорта pandas: {e}")
        logger.error(f"  Тип: {type(e).__name__}")
        logger.error(f"  Трассировка:\n{traceback.format_exc()}")
        return False
    
    # Шаг 4: Проверка совместимости
    logger.info("")
    logger.info("ШАГ 4: Проверка совместимости pandas и numpy")
    try:
        import pandas as pd
        import numpy as np
        
        df = pd.DataFrame({
            'a': np.array([1, 2, 3]),
            'b': np.array([4.0, 5.0, 6.0])
        })
        result = df['a'].sum()
        if result == 6:
            logger.info("✓ pandas и numpy совместимы")
        else:
            logger.error(f"✗ Несовместимость: ожидалось 6, получено {result}")
            return False
    except Exception as e:
        logger.error(f"✗ Ошибка совместимости: {e}")
        return False
    
    # Шаг 5: Проверка MetaTrader5 (если установлен)
    logger.info("")
    logger.info("ШАГ 5: Проверка импорта MetaTrader5 (после pandas)")
    try:
        import MetaTrader5 as mt5
        logger.info(f"✓ MetaTrader5 импортирован, версия: {mt5.__version__}")
        
        # Проверяем, что pandas все еще работает
        import pandas as pd
        df = pd.DataFrame({'test': [1, 2, 3]})
        if len(df) == 3:
            logger.info("✓ pandas работает после импорта MetaTrader5")
        else:
            logger.error("✗ pandas перестал работать после импорта MetaTrader5!")
            return False
    except ImportError:
        logger.warning("⚠ MetaTrader5 не установлен (пропуск)")
    except Exception as e:
        logger.error(f"✗ Ошибка при проверке MetaTrader5: {e}")
        return False
    
    logger.info("")
    logger.info("="*60)
    logger.info("ДИАГНОСТИКА ЗАВЕРШЕНА УСПЕШНО")
    logger.info("="*60)
    return True

if __name__ == "__main__":
    success = diagnose_pandas()
    sys.exit(0 if success else 1)

