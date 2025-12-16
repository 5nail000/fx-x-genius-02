#!/usr/bin/env python3
"""Скрипт для агрегации тиков в бары."""

import argparse
import sys
import traceback
from pathlib import Path

# Обработка критических ошибок Windows
if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes
    
    # Устанавливаем режим обработки ошибок для предотвращения окна критической ошибки
    kernel32 = ctypes.windll.kernel32
    
    # SEM_FAILCRITICALERRORS - не показывать окно критической ошибки
    # SEM_NOGPFAULTERRORBOX - не показывать окно GPF
    kernel32.SetErrorMode(0x0002 | 0x0001)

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
    print("Импорт src.data.storage...")
    from src.data.storage import load_dataframe
    print("✓ src.data.storage импортирован успешно")
    
    # Проверяем, что pandas все еще работает после импорта
    test_df = pd.DataFrame({'test': [1, 2, 3]})
    if len(test_df) == 3:
        print("✓ pandas работает после импорта storage")
    else:
        print("✗ ВНИМАНИЕ: pandas перестал работать после импорта storage!")
except SystemError as e:
    print(f"КРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА при импорте src.data.storage: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except OSError as e:
    print(f"КРИТИЧЕСКАЯ ОШИБКА ОС при импорте src.data.storage: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except ImportError as e:
    print(f"ОШИБКА ИМПОРТА: Не удалось импортировать src.data.storage: {e}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except Exception as e:
    print(f"НЕОЖИДАННАЯ ОШИБКА при импорте src.data.storage: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)

try:
    print("Импорт src.data.aggregator...")
    from src.data.aggregator import aggregate_ticks_to_bars
    print("✓ src.data.aggregator импортирован успешно")
    
    # Проверяем, что pandas все еще работает после импорта
    test_df = pd.DataFrame({'test': [1, 2, 3]})
    if len(test_df) == 3:
        print("✓ pandas работает после импорта aggregator")
    else:
        print("✗ ВНИМАНИЕ: pandas перестал работать после импорта aggregator!")
except SystemError as e:
    print(f"КРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА при импорте src.data.aggregator: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except OSError as e:
    print(f"КРИТИЧЕСКАЯ ОШИБКА ОС при импорте src.data.aggregator: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except ImportError as e:
    print(f"ОШИБКА ИМПОРТА: Не удалось импортировать src.data.aggregator: {e}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
except Exception as e:
    print(f"НЕОЖИДАННАЯ ОШИБКА при импорте src.data.aggregator: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Агрегация тиков в бары')
    parser.add_argument(
        '--symbol',
        type=str,
        default='EURUSD',
        help='Символ (по умолчанию: EURUSD)'
    )
    parser.add_argument(
        '--timeframe',
        type=str,
        default='M1',
        help='Таймфрейм (M1, M5, M15, H1) (по умолчанию: M1)'
    )
    parser.add_argument(
        '--ticks-file',
        type=str,
        default=None,
        help='Путь к файлу с тиками (если не указан, ищет в data/raw/ticks/)'
    )
    
    args = parser.parse_args()
    
    # Настраиваем логгер
    logger = setup_logger()
    
    try:
        # Загружаем тики
        if args.ticks_file:
            # Если указан файл, проверяем путь
            ticks_file_path = Path(args.ticks_file)
            
            # Если это относительный путь без директории, ищем в data/raw/ticks
            if not ticks_file_path.is_absolute() and ticks_file_path.parent == Path('.'):
                ticks_dir = Path("data/raw/ticks")
                ticks_path = ticks_dir / ticks_file_path.name
                logger.info(f"Поиск файла в {ticks_dir}...")
            else:
                ticks_path = ticks_file_path
            
            # Проверяем существование
            if not ticks_path.exists():
                logger.error(f"Файл не найден: {ticks_path}")
                logger.info(f"Полный путь: {ticks_path.absolute()}")
                logger.info("Проверьте:")
                logger.info("1. Правильность имени файла")
                logger.info("2. Что файл находится в data/raw/ticks/")
                logger.info("3. Или укажите полный путь к файлу")
                sys.exit(1)
            
            ticks_path = str(ticks_path)
        else:
            # Ищем последний файл с тиками для символа
            ticks_dir = Path("data/raw/ticks")
            if not ticks_dir.exists():
                logger.error(f"Директория с тиками не найдена: {ticks_dir}")
                sys.exit(1)
            
            ticks_files = list(ticks_dir.glob(f"{args.symbol}_ticks_*.parquet"))
            if not ticks_files:
                logger.error(f"Файлы с тиками не найдены в {ticks_dir}")
                logger.info(f"Искали файлы по паттерну: {args.symbol}_ticks_*.parquet")
                sys.exit(1)
            ticks_path = str(max(ticks_files, key=lambda p: p.stat().st_mtime))
            logger.info(f"Найден последний файл: {Path(ticks_path).name}")
        
        logger.info(f"Загрузка тиков из {ticks_path}...")
        
        # Проверяем размер файла
        ticks_file_path = Path(ticks_path)
        if ticks_file_path.exists():
            file_size_mb = ticks_file_path.stat().st_size / (1024 * 1024)
            logger.info(f"Размер файла: {file_size_mb:.2f} MB")
            
            # Для больших файлов предупреждаем
            if file_size_mb > 100:
                logger.info(f"ВНИМАНИЕ: Файл большой ({file_size_mb:.2f} MB)")
                logger.info("Загрузка может занять несколько минут, пожалуйста, подождите...")
        
        try:
            ticks_df = load_dataframe(ticks_path)
            
            if ticks_df is None:
                logger.error("Не удалось загрузить файл с тиками")
                sys.exit(1)
        except SystemError as e:
            logger.error(f"КРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА: {str(e)}")
            logger.error(f"Трассировка:\n{traceback.format_exc()}")
            sys.exit(1)
        except OSError as e:
            logger.error(f"КРИТИЧЕСКАЯ ОШИБКА ОС: {str(e)}")
            logger.error(f"Трассировка:\n{traceback.format_exc()}")
            sys.exit(1)
        except MemoryError as e:
            logger.error(f"Недостаточно памяти для загрузки файла: {e}")
            logger.error("Рекомендации:")
            logger.error("1. Закройте другие приложения")
            logger.error("2. Уменьшите период загрузки тиков (--days)")
            logger.error("3. Используйте 64-битный Python")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Ошибка при загрузке DataFrame: {e}")
            logger.error(f"Тип ошибки: {type(e).__name__}")
            logger.error(f"Трассировка:\n{traceback.format_exc()}")
            sys.exit(1)
        
        if ticks_df is None:
            logger.error("load_dataframe вернул None")
            sys.exit(1)
        
        if len(ticks_df) == 0:
            logger.error("DataFrame пуст после загрузки")
            sys.exit(1)
        
        logger.info(f"Загружено тиков: {len(ticks_df):,}")
        logger.info(f"Период тиков: {ticks_df.index.min()} - {ticks_df.index.max()}")
        logger.info(f"Колонки: {list(ticks_df.columns)}")
        
        # Агрегируем в бары
        logger.info(f"Агрегация тиков в бары {args.timeframe}...")
        bars_df = aggregate_ticks_to_bars(ticks_df, args.timeframe, symbol=args.symbol)
        
        if bars_df is None or len(bars_df) == 0:
            logger.error("Не удалось агрегировать тики в бары")
            sys.exit(1)
        
        # Детальная информация о созданных барах
        logger.info("="*60)
        logger.info("РЕЗУЛЬТАТЫ АГРЕГАЦИИ")
        logger.info("="*60)
        logger.info(f"Символ: {args.symbol}")
        logger.info(f"Таймфрейм: {args.timeframe}")
        logger.info(f"Создано баров: {len(bars_df):,}")
        logger.info(f"Период: {bars_df.index.min()} - {bars_df.index.max()}")
        
        # Вычисляем фактический период
        if len(bars_df) > 0:
            actual_days = (bars_df.index.max() - bars_df.index.min()).days
            logger.info(f"Фактический период: {actual_days} дней")
            
            # Статистика по барам
            if 'open' in bars_df.columns and 'close' in bars_df.columns:
                logger.info(f"Диапазон цен open: {bars_df['open'].min():.5f} - {bars_df['open'].max():.5f}")
                logger.info(f"Диапазон цен close: {bars_df['close'].min():.5f} - {bars_df['close'].max():.5f}")
            
            if 'volume' in bars_df.columns:
                logger.info(f"Общий объем: {bars_df['volume'].sum():,}")
                logger.info(f"Средний объем на бар: {bars_df['volume'].mean():.2f}")
        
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
        logger.error(f"Ошибка при агрегации: {str(e)}")
        logger.error(f"Тип ошибки: {type(e).__name__}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        sys.exit(1)

if __name__ == "__main__":
    main()

