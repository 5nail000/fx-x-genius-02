"""Пошаговый детектор конфликтов библиотек для load_ticks.py.

Этот тест проверяет каждую библиотеку по отдельности и их взаимодействие,
чтобы выявить конфликты, которые могут вызывать критическую ошибку.
"""

import sys
import traceback
import os
from pathlib import Path
from datetime import datetime

# Обработка критических ошибок Windows
if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes
    
    # Устанавливаем обработчик для предотвращения окна ошибки
    kernel32 = ctypes.windll.kernel32
    # SEM_FAILCRITICALERRORS - не показывать окно критической ошибки
    # SEM_NOGPFAULTERRORBOX - не показывать окно GPF
    kernel32.SetErrorMode(0x0002 | 0x0001)

# Добавляем корневую директорию проекта в путь
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logging import setup_logger

logger = setup_logger(log_level="INFO", log_to_file=False)


class LibraryConflictDetector:
    """Детектор конфликтов библиотек."""
    
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.step = 0
        
    def log_step(self, step_name: str):
        """Логирует начало шага."""
        self.step += 1
        logger.info(f"{'='*60}")
        logger.info(f"ШАГ {self.step}: {step_name}")
        logger.info(f"{'='*60}")
        
    def log_success(self, message: str):
        """Логирует успешное выполнение."""
        logger.info(f"✓ {message}")
        
    def log_error(self, message: str, exception: Exception = None):
        """Логирует ошибку."""
        error_msg = f"✗ {message}"
        if exception:
            error_msg += f"\n   Исключение: {type(exception).__name__}: {str(exception)}"
            error_msg += f"\n   Трассировка:\n{traceback.format_exc()}"
        logger.error(error_msg)
        self.errors.append((message, exception))
        
    def log_warning(self, message: str):
        """Логирует предупреждение."""
        logger.warning(f"⚠ {message}")
        self.warnings.append(message)
        
    def check_python_version(self):
        """Шаг 1: Проверка версии Python."""
        self.log_step("Проверка версии Python")
        try:
            version = sys.version_info
            logger.info(f"Python версия: {version.major}.{version.minor}.{version.micro}")
            if version.major < 3 or (version.major == 3 and version.minor < 8):
                self.log_error("Требуется Python 3.8 или выше")
            elif version.major == 3 and version.minor >= 13:
                # Python 3.13+ может иметь проблемы совместимости с некоторыми библиотеками
                self.log_warning(
                    f"Python {version.major}.{version.minor} - очень новая версия. "
                    "Некоторые библиотеки (pandas, numpy, MetaTrader5) могут быть несовместимы. "
                    "Рекомендуется использовать Python 3.10-3.12 для лучшей совместимости."
                )
                self.log_success(f"Версия Python: {version.major}.{version.minor}.{version.micro} (с предупреждением)")
            else:
                self.log_success(f"Версия Python подходит: {version.major}.{version.minor}.{version.micro}")
        except Exception as e:
            self.log_error("Ошибка при проверке версии Python", e)
            
    def check_import_stdlib(self):
        """Шаг 2: Проверка импорта стандартных библиотек."""
        self.log_step("Проверка импорта стандартных библиотек")
        stdlib_modules = [
            'argparse', 'sys', 'pathlib', 'datetime', 'logging', 'typing'
        ]
        for module_name in stdlib_modules:
            try:
                __import__(module_name)
                self.log_success(f"Импорт {module_name} успешен")
            except Exception as e:
                self.log_error(f"Ошибка импорта {module_name}", e)
                
    def check_import_pytz(self):
        """Шаг 3: Проверка импорта pytz."""
        self.log_step("Проверка импорта pytz")
        try:
            import pytz
            logger.info(f"pytz версия: {pytz.__version__}")
            # Проверяем работу
            utc = pytz.UTC
            now = datetime.now(utc)
            self.log_success(f"pytz работает корректно, версия: {pytz.__version__}")
        except ImportError as e:
            self.log_error("pytz не установлен", e)
        except Exception as e:
            self.log_error("Ошибка при работе с pytz", e)
            
    def check_import_pandas(self):
        """Шаг 4: Проверка импорта pandas."""
        self.log_step("Проверка импорта pandas")
        
        # Принудительно выводим лог
        import sys as sys_module
        sys_module.stdout.flush()
        
        # Проверяем, не был ли уже импортирован MetaTrader5 (может вызвать конфликт)
        if 'MetaTrader5' in sys.modules:
            logger.warning("MetaTrader5 уже импортирован до pandas - возможен конфликт!")
            logger.warning("Рекомендуется импортировать pandas ДО MetaTrader5")
            sys_module.stdout.flush()
        
        try:
            # Пробуем импортировать numpy сначала (pandas зависит от него)
            logger.info("Проверка зависимости numpy...")
            sys_module.stdout.flush()
            
            import numpy as np
            logger.info(f"numpy версия: {np.__version__}")
            sys_module.stdout.flush()
            
            # Теперь импортируем pandas - это критический момент
            logger.info("Импорт pandas...")
            logger.info("  (это может занять время или вызвать конфликт DLL)")
            sys_module.stdout.flush()
            
            # Проверяем, не импортирован ли pandas уже
            if 'pandas' in sys.modules:
                logger.info("  pandas уже импортирован в sys.modules")
                pd = sys.modules['pandas']
            else:
                # Пробуем импортировать pandas с детальной диагностикой
                logger.info("  Попытка импорта pandas...")
                sys_module.stdout.flush()
                
                try:
                    # Пробуем импортировать через __import__ для лучшего контроля
                    pd_module = __import__('pandas', fromlist=[''])
                    pd = pd_module
                    logger.info(f"✓ pandas импортирован через __import__")
                    sys_module.stdout.flush()
                except Exception as import_error1:
                    logger.warning(f"  Первая попытка импорта не удалась: {import_error1}")
                    sys_module.stdout.flush()
                    
                    # Пробуем обычный импорт
                    try:
                        import pandas as pd
                        logger.info(f"✓ pandas импортирован через import")
                        sys_module.stdout.flush()
                    except Exception as import_error2:
                        logger.error(f"✗ Ошибка при импорте pandas: {import_error2}")
                        logger.error(f"  Тип ошибки: {type(import_error2).__name__}")
                        logger.error(f"  Первая попытка: {import_error1}")
                        sys_module.stdout.flush()
                        raise
            
            logger.info(f"pandas версия: {pd.__version__}")
            sys_module.stdout.flush()
            
            # Проверяем работу
            logger.info("Тестирование создания DataFrame...")
            sys_module.stdout.flush()
            df = pd.DataFrame({'a': [1, 2, 3]})
            
            if len(df) == 3:
                logger.info("Тестирование операций с DataFrame...")
                sys_module.stdout.flush()
                # Дополнительные проверки
                result = df['a'].sum()
                if result == 6:
                    self.log_success(f"pandas работает корректно, версия: {pd.__version__}")
                else:
                    self.log_error(f"Ошибка в операциях pandas: ожидалось 6, получено {result}")
            else:
                self.log_error("pandas создал некорректный DataFrame")
                
        except ImportError as e:
            self.log_error("pandas не установлен", e)
            sys_module.stdout.flush()
        except SystemError as e:
            self.log_error("Системная ошибка при импорте pandas (возможен конфликт DLL)", e)
            sys_module.stdout.flush()
        except OSError as e:
            self.log_error("Ошибка ОС при импорте pandas (возможен конфликт библиотек)", e)
            sys_module.stdout.flush()
        except Exception as e:
            self.log_error("Ошибка при работе с pandas", e)
            sys_module.stdout.flush()
            
    def check_import_numpy(self):
        """Шаг 5: Проверка импорта numpy."""
        self.log_step("Проверка импорта numpy")
        try:
            import numpy as np
            logger.info(f"numpy версия: {np.__version__}")
            # Проверяем работу
            arr = np.array([1, 2, 3])
            if len(arr) == 3:
                self.log_success(f"numpy работает корректно, версия: {np.__version__}")
            else:
                self.log_error("numpy создал некорректный массив")
        except ImportError as e:
            self.log_error("numpy не установлен", e)
        except Exception as e:
            self.log_error("Ошибка при работе с numpy", e)
            
    def check_pandas_numpy_compatibility(self):
        """Шаг 6: Проверка совместимости pandas и numpy."""
        self.log_step("Проверка совместимости pandas и numpy")
        try:
            import pandas as pd
            import numpy as np
            
            # Создаем DataFrame с numpy массивами
            df = pd.DataFrame({
                'a': np.array([1, 2, 3]),
                'b': np.array([4.0, 5.0, 6.0])
            })
            
            # Проверяем операции
            result = df['a'].sum()
            if result == 6:
                self.log_success("pandas и numpy совместимы")
            else:
                self.log_error(f"Несовместимость pandas/numpy: ожидалось 6, получено {result}")
        except Exception as e:
            self.log_error("Ошибка совместимости pandas и numpy", e)
            
    def check_pandas_mt5_compatibility(self):
        """Шаг 6.5: Проверка совместимости pandas и MetaTrader5 (критично для Windows)."""
        self.log_step("Проверка совместимости pandas и MetaTrader5")
        try:
            # Сначала импортируем pandas
            logger.info("Импорт pandas...")
            import pandas as pd
            logger.info(f"pandas версия: {pd.__version__}")
            
            # Проверяем работу pandas
            df1 = pd.DataFrame({'test': [1, 2, 3]})
            if len(df1) != 3:
                self.log_error("pandas не работает до импорта MetaTrader5")
                return
            
            # Теперь импортируем MetaTrader5
            logger.info("Импорт MetaTrader5...")
            import MetaTrader5 as mt5
            logger.info(f"MetaTrader5 версия: {mt5.__version__}")
            
            # Проверяем, что pandas все еще работает
            logger.info("Проверка работы pandas после импорта MetaTrader5...")
            df2 = pd.DataFrame({'test': [4, 5, 6]})
            result = df2['test'].sum()
            
            if len(df2) == 3 and result == 15:
                self.log_success("pandas и MetaTrader5 совместимы (правильный порядок импорта)")
            else:
                self.log_error(f"Несовместимость pandas/MT5: pandas перестал работать корректно")
                
        except SystemError as e:
            self.log_error("Системная ошибка при проверке совместимости pandas/MT5 (конфликт DLL)", e)
        except OSError as e:
            self.log_error("Ошибка ОС при проверке совместимости pandas/MT5 (конфликт библиотек)", e)
        except Exception as e:
            self.log_error("Ошибка совместимости pandas и MetaTrader5", e)
            
    def check_import_pyarrow(self):
        """Шаг 7: Проверка импорта pyarrow."""
        self.log_step("Проверка импорта pyarrow")
        try:
            import pyarrow as pa
            logger.info(f"pyarrow версия: {pa.__version__}")
            # Проверяем работу
            import pandas as pd
            df = pd.DataFrame({'a': [1, 2, 3]})
            table = pa.Table.from_pandas(df)
            self.log_success(f"pyarrow работает корректно, версия: {pa.__version__}")
        except ImportError as e:
            self.log_error("pyarrow не установлен", e)
        except Exception as e:
            self.log_error("Ошибка при работе с pyarrow", e)
            
    def check_import_fastparquet(self):
        """Шаг 8: Проверка импорта fastparquet."""
        self.log_step("Проверка импорта fastparquet")
        try:
            import fastparquet
            logger.info(f"fastparquet версия: {fastparquet.__version__}")
            self.log_success(f"fastparquet импортирован, версия: {fastparquet.__version__}")
        except ImportError as e:
            self.log_warning("fastparquet не установлен (может быть необязательным)")
        except Exception as e:
            self.log_error("Ошибка при импорте fastparquet", e)
            
    def check_parquet_operations(self):
        """Шаг 9: Проверка операций с parquet."""
        self.log_step("Проверка операций с parquet")
        try:
            import pandas as pd
            import tempfile
            import os
            
            # Создаем тестовый DataFrame
            df = pd.DataFrame({
                'time': pd.date_range('2024-01-01', periods=10, freq='H'),
                'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            })
            
            # Пробуем сохранить через pyarrow
            with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
                tmp_path = tmp.name
                
            try:
                df.to_parquet(tmp_path, engine='pyarrow')
                
                # Пробуем загрузить
                df_loaded = pd.read_parquet(tmp_path, engine='pyarrow')
                
                if len(df_loaded) == len(df):
                    self.log_success("Операции с parquet (pyarrow) работают корректно")
                else:
                    self.log_error(f"Несоответствие данных: ожидалось {len(df)}, получено {len(df_loaded)}")
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                    
        except Exception as e:
            self.log_error("Ошибка при работе с parquet", e)
            
    def check_import_mt5(self):
        """Шаг 10: Проверка импорта MetaTrader5."""
        self.log_step("Проверка импорта MetaTrader5")
        
        # Проверяем, что pandas уже импортирован
        if 'pandas' not in sys.modules:
            logger.warning("pandas не импортирован перед MetaTrader5 - возможен конфликт!")
            logger.warning("Рекомендуется импортировать pandas ДО MetaTrader5")
        
        try:
            # Проверяем совместимость с pandas перед импортом MT5
            if 'pandas' in sys.modules:
                import pandas as pd
                logger.info(f"pandas уже импортирован (версия {pd.__version__}) - хорошо")
            
            logger.info("Импорт MetaTrader5...")
            import MetaTrader5 as mt5
            logger.info(f"MetaTrader5 версия: {mt5.__version__}")
            
            # Проверяем, что pandas все еще работает после импорта MT5
            if 'pandas' in sys.modules:
                import pandas as pd
                test_df = pd.DataFrame({'test': [1, 2, 3]})
                if len(test_df) == 3:
                    logger.info("pandas работает корректно после импорта MetaTrader5")
                else:
                    self.log_error("pandas перестал работать после импорта MetaTrader5!")
            
            self.log_success(f"MetaTrader5 импортирован, версия: {mt5.__version__}")
        except ImportError as e:
            self.log_error("MetaTrader5 не установлен", e)
        except SystemError as e:
            self.log_error("Системная ошибка при импорте MetaTrader5 (возможен конфликт DLL)", e)
        except OSError as e:
            self.log_error("Ошибка ОС при импорте MetaTrader5 (возможен конфликт библиотек)", e)
        except Exception as e:
            self.log_error("Ошибка при импорте MetaTrader5", e)
            
    def check_mt5_initialization(self):
        """Шаг 11: Проверка инициализации MT5 (без реального подключения)."""
        self.log_step("Проверка инициализации MT5 (без подключения)")
        try:
            import MetaTrader5 as mt5
            
            # Проверяем, что модуль доступен
            if hasattr(mt5, 'initialize'):
                self.log_success("MT5.initialize доступен")
            else:
                self.log_error("MT5.initialize не найден")
                
            if hasattr(mt5, 'shutdown'):
                self.log_success("MT5.shutdown доступен")
            else:
                self.log_error("MT5.shutdown не найден")
                
            # Не пытаемся реально инициализировать, так как может не быть терминала
            self.log_warning("Пропущена реальная инициализация MT5 (требуется запущенный терминал)")
            
        except Exception as e:
            self.log_error("Ошибка при проверке MT5", e)
            
    def check_import_talib(self):
        """Шаг 12: Проверка импорта TA-Lib."""
        self.log_step("Проверка импорта TA-Lib")
        try:
            import talib
            logger.info(f"TA-Lib версия: {talib.__version__}")
            self.log_success(f"TA-Lib импортирован, версия: {talib.__version__}")
        except ImportError as e:
            self.log_warning("TA-Lib не установлен или не может быть импортирован (может быть необязательным для load_ticks)")
        except Exception as e:
            self.log_error("Ошибка при импорте TA-Lib", e)
            
    def check_import_ta(self):
        """Шаг 13: Проверка импорта ta."""
        self.log_step("Проверка импорта ta")
        try:
            import ta
            logger.info(f"ta версия: {ta.__version__}")
            self.log_success(f"ta импортирован, версия: {ta.__version__}")
        except ImportError as e:
            self.log_warning("ta не установлен (может быть необязательным для load_ticks)")
        except Exception as e:
            self.log_error("Ошибка при импорте ta", e)
            
    def check_project_imports(self):
        """Шаг 14: Проверка импорта модулей проекта."""
        self.log_step("Проверка импорта модулей проекта")
        
        # Проверяем порядок импортов перед загрузкой модулей проекта
        logger.info("Проверка порядка импортов...")
        if 'pandas' in sys.modules and 'MetaTrader5' in sys.modules:
            # Проверяем, какой модуль был импортирован первым
            pandas_time = sys.modules['pandas'].__file__ if hasattr(sys.modules['pandas'], '__file__') else None
            mt5_time = sys.modules['MetaTrader5'].__file__ if hasattr(sys.modules['MetaTrader5'], '__file__') else None
            logger.info(f"pandas импортирован: {pandas_time is not None}")
            logger.info(f"MetaTrader5 импортирован: {mt5_time is not None}")
        
        try:
            logger.info("Импорт src.data.loader...")
            from src.data.loader import load_ticks_by_days, initialize_mt5
            self.log_success("Импорт src.data.loader успешен")
            
            # Проверяем, что pandas все еще работает
            if 'pandas' in sys.modules:
                import pandas as pd
                test_df = pd.DataFrame({'test': [1, 2, 3]})
                if len(test_df) == 3:
                    logger.info("pandas работает после импорта src.data.loader")
                else:
                    self.log_error("pandas перестал работать после импорта src.data.loader!")
                    
        except ImportError as e:
            self.log_error("Ошибка импорта src.data.loader", e)
        except SystemError as e:
            self.log_error("Системная ошибка при импорте модулей проекта (возможен конфликт DLL)", e)
        except OSError as e:
            self.log_error("Ошибка ОС при импорте модулей проекта (возможен конфликт библиотек)", e)
        except Exception as e:
            self.log_error("Ошибка при импорте модулей проекта", e)
            
        try:
            from src.utils.logging import setup_logger
            self.log_success("Импорт src.utils.logging успешен")
        except ImportError as e:
            self.log_error("Ошибка импорта src.utils.logging", e)
        except Exception as e:
            self.log_error("Ошибка при импорте src.utils.logging", e)
            
    def check_version_conflicts(self):
        """Шаг 15: Проверка конфликтов версий."""
        self.log_step("Проверка конфликтов версий библиотек")
        try:
            import pandas as pd
            import numpy as np
            
            # Проверяем совместимость версий
            pandas_version = pd.__version__
            numpy_version = np.__version__
            
            logger.info(f"pandas: {pandas_version}, numpy: {numpy_version}")
            
            # pandas 2.0+ требует numpy >= 1.23.0
            pandas_major = int(pandas_version.split('.')[0])
            pandas_minor = int(pandas_version.split('.')[1]) if '.' in pandas_version[1:] else 0
            
            numpy_major = int(numpy_version.split('.')[0])
            numpy_minor = int(numpy_version.split('.')[1]) if '.' in numpy_version[1:] else 0
            
            if pandas_major >= 2:
                if numpy_major < 1 or (numpy_major == 1 and numpy_minor < 23):
                    self.log_error(
                        f"Несовместимость версий: pandas {pandas_version} требует numpy >= 1.23.0, "
                        f"установлен numpy {numpy_version}"
                    )
                else:
                    self.log_success("Версии pandas и numpy совместимы")
            else:
                self.log_success("Версии pandas и numpy совместимы (pandas < 2.0)")
                
        except Exception as e:
            self.log_error("Ошибка при проверке конфликтов версий", e)
            
    def check_memory_operations(self):
        """Шаг 16: Проверка операций с памятью (симуляция загрузки данных)."""
        self.log_step("Проверка операций с памятью")
        try:
            import pandas as pd
            import numpy as np
            
            # Создаем большой DataFrame (симуляция загрузки тиков)
            logger.info("Создание тестового DataFrame (10000 строк)...")
            df = pd.DataFrame({
                'time': pd.date_range('2024-01-01', periods=10000, freq='S'),
                'bid': np.random.rand(10000) * 1.1 + 1.0,
                'ask': np.random.rand(10000) * 1.1 + 1.0,
                'volume': np.random.randint(1, 100, 10000)
            })
            
            # Операции с данными
            df['spread'] = df['ask'] - df['bid']
            df.set_index('time', inplace=True)
            
            # Проверяем размер
            memory_usage = df.memory_usage(deep=True).sum() / 1024 / 1024  # MB
            logger.info(f"Использование памяти: {memory_usage:.2f} MB")
            
            if len(df) == 10000:
                self.log_success(f"Операции с памятью работают корректно ({memory_usage:.2f} MB)")
            else:
                self.log_error(f"Ошибка: ожидалось 10000 строк, получено {len(df)}")
                
        except MemoryError as e:
            self.log_error("Недостаточно памяти для операций", e)
        except Exception as e:
            self.log_error("Ошибка при операциях с памятью", e)
            
    def check_datetime_operations(self):
        """Шаг 17: Проверка операций с датами и временем."""
        self.log_step("Проверка операций с датами и временем")
        try:
            import pandas as pd
            import pytz
            from datetime import datetime, timedelta
            
            # Тестируем операции с датами (как в load_ticks.py)
            date_to = datetime.now(pytz.UTC)
            date_from = date_to - timedelta(days=700)
            
            # Конвертация в UTC
            date_from_utc = date_from.replace(tzinfo=pytz.UTC) if date_from.tzinfo is None else date_from.astimezone(pytz.UTC)
            date_to_utc = date_to.replace(tzinfo=pytz.UTC) if date_to.tzinfo is None else date_to.astimezone(pytz.UTC)
            
            # Создаем DataFrame с датами
            dates = pd.date_range(date_from_utc, date_to_utc, freq='H')
            df = pd.DataFrame({'time': dates})
            df['time'] = pd.to_datetime(df['time'], unit='s', errors='coerce')
            
            self.log_success(f"Операции с датами работают корректно (создано {len(dates)} дат)")
            
        except Exception as e:
            self.log_error("Ошибка при операциях с датами", e)
            
    def run_all_checks(self):
        """Запускает все проверки."""
        logger.info(f"{'='*60}")
        logger.info("НАЧАЛО ДЕТЕКЦИИ КОНФЛИКТОВ БИБЛИОТЕК")
        logger.info(f"{'='*60}")
        logger.info(f"Время начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("")
        
        # Базовые проверки
        self.check_python_version()
        self.check_import_stdlib()
        
        # Проверка зависимостей
        self.check_import_pytz()
        self.check_import_pandas()
        self.check_import_numpy()
        self.check_pandas_numpy_compatibility()
        self.check_pandas_mt5_compatibility()
        
        # Проверка работы с данными
        self.check_import_pyarrow()
        self.check_import_fastparquet()
        self.check_parquet_operations()
        
        # Проверка MT5
        self.check_import_mt5()
        self.check_mt5_initialization()
        
        # Проверка дополнительных библиотек
        self.check_import_talib()
        self.check_import_ta()
        
        # Проверка проекта
        self.check_project_imports()
        
        # Проверка конфликтов
        self.check_version_conflicts()
        self.check_memory_operations()
        self.check_datetime_operations()
        
        # Итоги
        logger.info("")
        logger.info(f"{'='*60}")
        logger.info("ИТОГИ ДЕТЕКЦИИ")
        logger.info(f"{'='*60}")
        logger.info(f"Всего проверок: {self.step}")
        logger.info(f"Ошибок: {len(self.errors)}")
        logger.info(f"Предупреждений: {len(self.warnings)}")
        
        if self.errors:
            logger.error("")
            logger.error("ОБНАРУЖЕНЫ ОШИБКИ:")
            for i, (msg, exc) in enumerate(self.errors, 1):
                logger.error(f"{i}. {msg}")
                if exc:
                    logger.error(f"   {type(exc).__name__}: {str(exc)}")
        else:
            logger.info("Критических ошибок не обнаружено!")
            
        if self.warnings:
            logger.warning("")
            logger.warning("ПРЕДУПРЕЖДЕНИЯ:")
            for i, msg in enumerate(self.warnings, 1):
                logger.warning(f"{i}. {msg}")
                
        logger.info("")
        logger.info(f"Время окончания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"{'='*60}")
        
        return len(self.errors) == 0


def main():
    """Главная функция для запуска детектора."""
    try:
        detector = LibraryConflictDetector()
        success = detector.run_all_checks()
        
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
        logger.error("")
        logger.error("Возможные причины:")
        logger.error("1. Конфликт DLL библиотек (pandas, numpy, MetaTrader5)")
        logger.error("2. Несовместимость версий библиотек")
        logger.error("3. Поврежденные установки библиотек")
        logger.error("4. Конфликт с системными библиотеками Windows")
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

