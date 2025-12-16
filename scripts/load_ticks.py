#!/usr/bin/env python3
"""Скрипт для загрузки тиков из MT5."""

import argparse
import sys
import traceback
from pathlib import Path
from datetime import datetime, timedelta
import pytz

# Обработка критических ошибок Windows
if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes
    
    # Устанавливаем режим обработки ошибок для предотвращения окна критической ошибки
    kernel32 = ctypes.windll.kernel32
    
    # SEM_FAILCRITICALERRORS - не показывать окно критической ошибки
    # SEM_NOGPFAULTERRORBOX - не показывать окно GPF
    kernel32.SetErrorMode(0x0002 | 0x0001)
    
    # Устанавливаем обработчик необработанных исключений
    def exception_handler(exc_info):
        """Обработчик необработанных исключений Windows."""
        exc_type, exc_value, exc_traceback = exc_info
        print("\n" + "="*60)
        print("КРИТИЧЕСКАЯ ОШИБКА WINDOWS!")
        print("="*60)
        print(f"Тип: {exc_type}")
        print(f"Значение: {exc_value}")
        if exc_traceback:
            print(f"Трассировка:\n{''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))}")
        return 1  # EXCEPTION_EXECUTE_HANDLER
    
    # Регистрируем обработчик (это может не сработать для всех типов ошибок)
    try:
        # Попытка установить обработчик через SetUnhandledExceptionFilter
        # Но это сложно сделать из Python, поэтому полагаемся на SetErrorMode
        pass
    except:
        pass

# Добавляем корневую директорию проекта в путь
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ВАЖНО: Импортируем pandas ДО других модулей для избежания конфликтов DLL
try:
    import pandas as pd
    import numpy as np
    print(f"pandas версия: {pd.__version__}")
    print(f"numpy версия: {np.__version__}")
except Exception as e:
    print(f"КРИТИЧЕСКАЯ ОШИБКА: Не удалось импортировать pandas/numpy: {e}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)

# Импортируем модули проекта с защитой от критических ошибок
try:
    print("Импорт src.utils.logging...")
    from src.utils.logging import setup_logger
    print("✓ src.utils.logging импортирован успешно")
except Exception as e:
    print(f"КРИТИЧЕСКАЯ ОШИБКА: Не удалось импортировать src.utils.logging: {e}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)

try:
    print("Импорт src.data.loader...")
    print("  (это может вызвать конфликт DLL, если MetaTrader5 несовместим с pandas)")
    
    # Пробуем импортировать по частям для лучшей диагностики
    try:
        print("  - Импорт storage...")
        from src.data import storage
        print("  ✓ storage импортирован")
    except Exception as e:
        print(f"  ✗ Ошибка импорта storage: {e}")
        raise
    
    try:
        print("  - Импорт loader (с MetaTrader5)...")
        from src.data.loader import load_ticks_by_days, initialize_mt5
        print("  ✓ loader импортирован успешно")
    except Exception as e:
        print(f"  ✗ Ошибка импорта loader: {e}")
        print(f"  Тип ошибки: {type(e).__name__}")
        raise
    
    print("✓ src.data.loader импортирован успешно")
    
    # Проверяем, что pandas все еще работает после импорта
    print("Проверка работы pandas после импорта...")
    test_df = pd.DataFrame({'test': [1, 2, 3]})
    if len(test_df) == 3:
        result = test_df['test'].sum()
        if result == 6:
            print("✓ pandas работает корректно после импорта модулей проекта")
        else:
            print(f"✗ ВНИМАНИЕ: pandas работает некорректно (сумма = {result}, ожидалось 6)")
    else:
        print("✗ ВНИМАНИЕ: pandas перестал работать после импорта модулей!")
except SystemError as e:
    print(f"КРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА при импорте src.data.loader: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    print("\nВозможные причины:")
    print("1. Конфликт DLL между pandas и MetaTrader5")
    print("2. Несовместимость версий библиотек")
    print("3. Поврежденные установки библиотек")
    sys.exit(1)
except OSError as e:
    print(f"КРИТИЧЕСКАЯ ОШИБКА ОС при импорте src.data.loader: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except ImportError as e:
    print(f"ОШИБКА ИМПОРТА: Не удалось импортировать src.data.loader: {e}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except Exception as e:
    print(f"НЕОЖИДАННАЯ ОШИБКА при импорте src.data.loader: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Загрузка тиков из MT5')
    parser.add_argument(
        '--symbol',
        type=str,
        default='EURUSD',
        help='Символ (по умолчанию: EURUSD)'
    )
    parser.add_argument(
        '--days',
        type=int,
        default=650,
        help='Количество дней для загрузки (по умолчанию: 650)'
    )
    parser.add_argument(
        '--terminal-path',
        type=str,
        default=None,
        help='Путь к терминалу MT5'
    )
    
    args = parser.parse_args()
    
    # Настраиваем логгер
    logger = setup_logger()
    
    try:
        # Инициализируем MT5
        if args.terminal_path:
            if not initialize_mt5(args.terminal_path):
                logger.error("Не удалось инициализировать MT5")
                sys.exit(1)
        else:
            if not initialize_mt5():
                logger.error("Не удалось инициализировать MT5. Укажите --terminal-path")
                sys.exit(1)
        
        # Загружаем тики
        logger.info(f"Загрузка тиков {args.symbol} за последние {args.days} дней...")
        ticks_df = load_ticks_by_days(args.symbol, args.days, args.terminal_path)
        
        if ticks_df is None or len(ticks_df) == 0:
            logger.error("Не удалось загрузить тики")
            logger.info("Рекомендации:")
            logger.info("1. Убедитесь, что терминал MT5 запущен и подключен к брокеру")
            logger.info("2. Проверьте, что символ доступен в Market Watch")
            logger.info("3. Попробуйте уменьшить период (например, --days 30)")
            logger.info("4. Укажите путь к терминалу: --terminal-path")
            sys.exit(1)
        
        # Детальная информация о загруженных тиках
        logger.info("="*60)
        logger.info("РЕЗУЛЬТАТЫ ЗАГРУЗКИ ТИКОВ")
        logger.info("="*60)
        logger.info(f"Символ: {args.symbol}")
        logger.info(f"Загружено тиков: {len(ticks_df):,}")
        logger.info(f"Период данных: {ticks_df.index.min()} - {ticks_df.index.max()}")
        
        # Вычисляем фактический период
        actual_days = (ticks_df.index.max() - ticks_df.index.min()).days
        logger.info(f"Фактический период: {actual_days} дней")
        
        if actual_days < args.days:
            logger.warning(f"Запрошено {args.days} дней, но доступно только {actual_days} дней")
        
        # Статистика по тикам
        if 'bid' in ticks_df.columns and 'ask' in ticks_df.columns:
            logger.info(f"Диапазон цен bid: {ticks_df['bid'].min():.5f} - {ticks_df['bid'].max():.5f}")
            logger.info(f"Диапазон цен ask: {ticks_df['ask'].min():.5f} - {ticks_df['ask'].max():.5f}")
            if 'spread' in ticks_df.columns:
                logger.info(f"Средний спред: {ticks_df['spread'].mean():.5f}")
        
        # Количество тиков в день
        unique_dates = ticks_df.index.normalize().nunique()
        if unique_dates > 0:
            ticks_per_day = len(ticks_df) / unique_dates
            logger.info(f"Среднее количество тиков в день: {ticks_per_day:.0f}")
        
        logger.info("="*60)
        
    except SystemError as e:
        logger.error(f"Системная ошибка (возможен конфликт DLL): {str(e)}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        sys.exit(1)
    except OSError as e:
        logger.error(f"Ошибка ОС (возможен конфликт библиотек): {str(e)}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        sys.exit(1)
    except ImportError as e:
        logger.error(f"Ошибка импорта: {str(e)}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Ошибка при загрузке тиков: {str(e)}")
        logger.error(f"Тип ошибки: {type(e).__name__}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        sys.exit(1)

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code if exit_code is not None else 0)
    except KeyboardInterrupt:
        print("\nПрервано пользователем")
        sys.exit(130)
    except SystemExit:
        raise  # Пропускаем SystemExit
    except SystemError as e:
        print(f"\nКРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА: {e}")
        print(f"Трассировка:\n{traceback.format_exc()}")
        sys.exit(1)
    except Exception as e:
        print(f"\nНЕОЖИДАННАЯ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        print(f"Тип: {type(e).__name__}")
        print(f"Трассировка:\n{traceback.format_exc()}")
        sys.exit(1)

