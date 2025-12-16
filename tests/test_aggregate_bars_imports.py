"""Пошаговый тест импортов для aggregate_bars.py.

Этот тест проверяет каждый импорт отдельно с детальным логированием,
чтобы выявить, где именно происходит краш при импорте модулей.
"""

import sys
import traceback
import os
from pathlib import Path
from datetime import datetime

# Обработка критических ошибок Windows
if sys.platform == 'win32':
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetErrorMode(0x0002 | 0x0001)  # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX

# Добавляем корневую директорию проекта в путь
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logging import setup_logger

logger = setup_logger(log_level="INFO", log_to_file=False)


class AggregateBarsImportTester:
    """Тестер импортов для aggregate_bars.py."""
    
    def __init__(self):
        self.errors = []
        self.step = 0
        
    def log_step(self, step_name: str):
        """Логирует начало шага."""
        self.step += 1
        logger.info("")
        logger.info("="*60)
        logger.info(f"ШАГ {self.step}: {step_name}")
        logger.info("="*60)
        sys.stdout.flush()
        
    def log_success(self, message: str):
        """Логирует успешное выполнение."""
        logger.info(f"✓ {message}")
        sys.stdout.flush()
        
    def log_error(self, message: str, exception: Exception = None):
        """Логирует ошибку."""
        error_msg = f"✗ {message}"
        if exception:
            error_msg += f"\n   Исключение: {type(exception).__name__}: {str(exception)}"
            error_msg += f"\n   Трассировка:\n{traceback.format_exc()}"
        logger.error(error_msg)
        self.errors.append((message, exception))
        sys.stdout.flush()
        
    def check_pandas_before_imports(self):
        """ШАГ 1: Проверка pandas перед импортом модулей."""
        self.log_step("Проверка pandas перед импортом модулей")
        
        try:
            logger.info("Импорт pandas...")
            sys.stdout.flush()
            import pandas as pd
            logger.info(f"✓ pandas импортирован, версия: {pd.__version__}")
            sys.stdout.flush()
            
            logger.info("Тестирование создания DataFrame...")
            sys.stdout.flush()
            test_df = pd.DataFrame({'test': [1, 2, 3]})
            if len(test_df) == 3:
                result = test_df['test'].sum()
                if result == 6:
                    self.log_success("pandas работает корректно")
                    return True
                else:
                    self.log_error(f"pandas работает некорректно (сумма = {result}, ожидалось 6)")
                    return False
            else:
                self.log_error("pandas создал некорректный DataFrame")
                return False
        except SystemError as e:
            self.log_error("Системная ошибка при импорте pandas (возможен конфликт DLL)", e)
            return False
        except OSError as e:
            self.log_error("Ошибка ОС при импорте pandas (возможен конфликт библиотек)", e)
            return False
        except Exception as e:
            self.log_error("Ошибка при проверке pandas", e)
            return False
    
    def check_import_logging(self):
        """ШАГ 2: Импорт src.utils.logging."""
        self.log_step("Импорт src.utils.logging")
        
        try:
            logger.info("Попытка импорта setup_logger...")
            sys.stdout.flush()
            from src.utils.logging import setup_logger
            logger.info("✓ setup_logger импортирован")
            sys.stdout.flush()
            
            logger.info("Тестирование setup_logger...")
            sys.stdout.flush()
            test_logger = setup_logger(log_level="INFO", log_to_file=False)
            test_logger.info("Тестовое сообщение из setup_logger")
            logger.info("✓ setup_logger работает корректно")
            sys.stdout.flush()
            
            # Проверяем, что pandas все еще работает
            import pandas as pd
            test_df = pd.DataFrame({'test': [1, 2, 3]})
            if len(test_df) == 3:
                logger.info("✓ pandas работает после импорта logging")
            else:
                self.log_error("pandas перестал работать после импорта logging")
                return False
            
            self.log_success("Импорт src.utils.logging успешен")
            return True
        except ImportError as e:
            self.log_error("Ошибка импорта src.utils.logging", e)
            return False
        except SystemError as e:
            self.log_error("Системная ошибка при импорте src.utils.logging (возможен конфликт DLL)", e)
            return False
        except Exception as e:
            self.log_error("Ошибка при работе с src.utils.logging", e)
            return False
    
    def check_import_storage(self):
        """ШАГ 3: Импорт src.data.storage."""
        self.log_step("Импорт src.data.storage")
        
        try:
            logger.info("Попытка импорта модуля storage...")
            sys.stdout.flush()
            from src.data import storage
            logger.info("✓ Модуль storage импортирован")
            sys.stdout.flush()
            
            logger.info("Импорт функции load_dataframe...")
            sys.stdout.flush()
            from src.data.storage import load_dataframe
            logger.info("✓ load_dataframe импортирован")
            sys.stdout.flush()
            
            # Проверяем, что pandas все еще работает
            import pandas as pd
            test_df = pd.DataFrame({'test': [1, 2, 3]})
            if len(test_df) == 3:
                logger.info("✓ pandas работает после импорта storage")
            else:
                self.log_error("pandas перестал работать после импорта storage")
                return False
            
            # Проверяем наличие pyarrow (используется в storage)
            try:
                import pyarrow
                logger.info(f"✓ pyarrow доступен, версия: {pyarrow.__version__}")
            except ImportError:
                logger.warning("⚠ pyarrow не импортирован (может быть проблемой для storage)")
            
            self.log_success("Импорт src.data.storage успешен")
            return True
        except ImportError as e:
            self.log_error("Ошибка импорта src.data.storage", e)
            return False
        except SystemError as e:
            self.log_error("Системная ошибка при импорте src.data.storage (возможен конфликт DLL)", e)
            return False
        except OSError as e:
            self.log_error("Ошибка ОС при импорте src.data.storage (возможен конфликт библиотек)", e)
            return False
        except Exception as e:
            self.log_error("Ошибка при импорте src.data.storage", e)
            return False
    
    def check_import_aggregator(self):
        """ШАГ 4: Импорт src.data.aggregator."""
        self.log_step("Импорт src.data.aggregator")
        
        try:
            logger.info("Попытка импорта модуля aggregator...")
            sys.stdout.flush()
            from src.data import aggregator
            logger.info("✓ Модуль aggregator импортирован")
            sys.stdout.flush()
            
            logger.info("Импорт функции aggregate_ticks_to_bars...")
            sys.stdout.flush()
            from src.data.aggregator import aggregate_ticks_to_bars
            logger.info("✓ aggregate_ticks_to_bars импортирован")
            sys.stdout.flush()
            
            # Проверяем, что pandas все еще работает
            import pandas as pd
            test_df = pd.DataFrame({'test': [1, 2, 3]})
            if len(test_df) == 3:
                logger.info("✓ pandas работает после импорта aggregator")
            else:
                self.log_error("pandas перестал работать после импорта aggregator")
                return False
            
            # Пробуем вызвать функцию с тестовыми данными
            logger.info("Тестирование aggregate_ticks_to_bars...")
            sys.stdout.flush()
            
            # Создаем тестовые тики
            test_ticks = pd.DataFrame({
                'bid': [1.1000, 1.1001, 1.1002, 1.1001, 1.1000] * 20,
                'ask': [1.1001, 1.1002, 1.1003, 1.1002, 1.1001] * 20,
                'volume': [1] * 100
            })
            test_ticks.index = pd.date_range('2024-01-01 00:00:00', periods=100, freq='s', tz='UTC')
            
            logger.info(f"Создан тестовый DataFrame с {len(test_ticks)} тиками")
            sys.stdout.flush()
            
            test_bars = aggregate_ticks_to_bars(test_ticks, 'M1')
            
            if test_bars is not None and len(test_bars) > 0:
                logger.info(f"✓ aggregate_ticks_to_bars работает (создано {len(test_bars)} баров)")
                logger.info(f"  Колонки: {list(test_bars.columns)}")
                sys.stdout.flush()
            else:
                self.log_error("aggregate_ticks_to_bars вернул пустой результат")
                return False
            
            self.log_success("Импорт src.data.aggregator успешен")
            return True
        except ImportError as e:
            self.log_error("Ошибка импорта src.data.aggregator", e)
            return False
        except SystemError as e:
            self.log_error("Системная ошибка при импорте src.data.aggregator (возможен конфликт DLL)", e)
            return False
        except OSError as e:
            self.log_error("Ошибка ОС при импорте src.data.aggregator (возможен конфликт библиотек)", e)
            return False
        except Exception as e:
            self.log_error("Ошибка при импорте src.data.aggregator", e)
            return False
    
    def check_full_import_sequence(self):
        """ШАГ 5: Полная последовательность импортов как в aggregate_bars.py."""
        self.log_step("Полная последовательность импортов (как в aggregate_bars.py)")
        
        try:
            logger.info("Имитация импортов из aggregate_bars.py...")
            sys.stdout.flush()
            
            # Импортируем в том же порядке, что и в aggregate_bars.py
            # sys уже импортирован в начале файла, не импортируем снова
            logger.info("1. Импорт argparse, pathlib...")
            sys.stdout.flush()
            import argparse
            from pathlib import Path
            logger.info("✓ Стандартные библиотеки импортированы")
            sys.stdout.flush()
            
            logger.info("2. Импорт src.data.aggregator...")
            sys.stdout.flush()
            from src.data.aggregator import aggregate_ticks_to_bars
            logger.info("✓ aggregate_ticks_to_bars импортирован")
            sys.stdout.flush()
            
            logger.info("3. Импорт src.data.storage...")
            sys.stdout.flush()
            from src.data.storage import load_dataframe
            logger.info("✓ load_dataframe импортирован")
            sys.stdout.flush()
            
            logger.info("4. Импорт src.utils.logging...")
            sys.stdout.flush()
            from src.utils.logging import setup_logger
            logger.info("✓ setup_logger импортирован")
            sys.stdout.flush()
            
            # Проверяем, что все работает
            import pandas as pd
            test_df = pd.DataFrame({'test': [1, 2, 3]})
            if len(test_df) == 3:
                logger.info("✓ pandas работает после всех импортов")
            else:
                self.log_error("pandas перестал работать после всех импортов")
                return False
            
            self.log_success("Полная последовательность импортов успешна")
            return True
        except Exception as e:
            self.log_error("Ошибка при полной последовательности импортов", e)
            return False
    
    def run_all_checks(self):
        """Запускает все проверки."""
        logger.info("="*60)
        logger.info("НАЧАЛО ТЕСТИРОВАНИЯ ИМПОРТОВ ДЛЯ aggregate_bars.py")
        logger.info("="*60)
        logger.info(f"Время начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("")
        
        success = True
        
        # Последовательные проверки
        if not self.check_pandas_before_imports():
            success = False
            logger.error("Остановка тестирования: pandas не работает")
            return False
        
        if not self.check_import_logging():
            success = False
        
        if not self.check_import_storage():
            success = False
        
        if not self.check_import_aggregator():
            success = False
        
        if not self.check_full_import_sequence():
            success = False
        
        # Итоги
        logger.info("")
        logger.info("="*60)
        logger.info("ИТОГИ ТЕСТИРОВАНИЯ")
        logger.info("="*60)
        logger.info(f"Всего проверок: {self.step}")
        logger.info(f"Ошибок: {len(self.errors)}")
        
        if self.errors:
            logger.error("")
            logger.error("ОБНАРУЖЕНЫ ОШИБКИ:")
            for i, (msg, exc) in enumerate(self.errors, 1):
                logger.error(f"{i}. {msg}")
                if exc:
                    logger.error(f"   {type(exc).__name__}: {str(exc)}")
        else:
            logger.info("Все проверки пройдены успешно!")
            
        logger.info("")
        logger.info(f"Время окончания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("="*60)
        
        return success


def main():
    """Главная функция для запуска теста."""
    try:
        tester = AggregateBarsImportTester()
        success = tester.run_all_checks()
        
        if success:
            logger.info("Все проверки пройдены успешно!")
            return 0
        else:
            logger.error("Обнаружены проблемы! Проверьте логи выше.")
            return 1
    except SystemError as e:
        logger.error("="*60)
        logger.error("КРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА!")
        logger.error("="*60)
        logger.error(f"Ошибка: {str(e)}")
        logger.error(f"Тип: {type(e).__name__}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        return 1
    except OSError as e:
        logger.error("="*60)
        logger.error("КРИТИЧЕСКАЯ ОШИБКА ОС!")
        logger.error("="*60)
        logger.error(f"Ошибка: {str(e)}")
        logger.error(f"Тип: {type(e).__name__}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        return 1
    except Exception as e:
        logger.error("="*60)
        logger.error("НЕОЖИДАННАЯ КРИТИЧЕСКАЯ ОШИБКА!")
        logger.error("="*60)
        logger.error(f"Ошибка: {str(e)}")
        logger.error(f"Тип: {type(e).__name__}")
        logger.error(f"Трассировка:\n{traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

