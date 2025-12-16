#!/usr/bin/env python3
"""Простой тест импорта pandas для диагностики проблемы."""

import sys
import traceback

# Обработка критических ошибок Windows
if sys.platform == 'win32':
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetErrorMode(0x0002 | 0x0001)  # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX

print("="*60)
print("ТЕСТ ИМПОРТА PANDAS")
print("="*60)
print(f"Python версия: {sys.version}")
print(f"Платформа: {sys.platform}")
print()

# Шаг 1: numpy
print("ШАГ 1: Импорт numpy...")
sys.stdout.flush()
try:
    import numpy as np
    print(f"✓ numpy импортирован, версия: {np.__version__}")
    sys.stdout.flush()
except Exception as e:
    print(f"✗ Ошибка импорта numpy: {e}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)

# Шаг 2: pandas
print()
print("ШАГ 2: Импорт pandas...")
print("  (это критический момент - может зависнуть или вылететь)")
sys.stdout.flush()

try:
    # Пробуем импортировать pandas
    print("  Попытка импорта...")
    sys.stdout.flush()
    
    import pandas as pd
    print(f"✓ pandas импортирован успешно!")
    sys.stdout.flush()
    
    print(f"  Версия pandas: {pd.__version__}")
    sys.stdout.flush()
    
    # Тест работы
    print("  Тест создания DataFrame...")
    sys.stdout.flush()
    df = pd.DataFrame({'test': [1, 2, 3]})
    
    print("  Тест операций...")
    sys.stdout.flush()
    result = df['test'].sum()
    
    if result == 6:
        print("✓ pandas работает корректно!")
    else:
        print(f"✗ pandas работает некорректно (сумма = {result}, ожидалось 6)")
        sys.exit(1)
        
except SystemError as e:
    print()
    print("="*60)
    print("КРИТИЧЕСКАЯ СИСТЕМНАЯ ОШИБКА!")
    print("="*60)
    print(f"Ошибка: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    print()
    print("Возможные причины:")
    print("1. Конфликт DLL между pandas и другими библиотеками")
    print("2. Несовместимость версий pandas/numpy с Python 3.13")
    print("3. Поврежденная установка pandas")
    sys.exit(1)
    
except OSError as e:
    print()
    print("="*60)
    print("КРИТИЧЕСКАЯ ОШИБКА ОС!")
    print("="*60)
    print(f"Ошибка: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
    
except ImportError as e:
    print()
    print("="*60)
    print("ОШИБКА ИМПОРТА!")
    print("="*60)
    print(f"Ошибка: {e}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)
    
except Exception as e:
    print()
    print("="*60)
    print("НЕОЖИДАННАЯ ОШИБКА!")
    print("="*60)
    print(f"Ошибка: {e}")
    print(f"Тип: {type(e).__name__}")
    print(f"Трассировка:\n{traceback.format_exc()}")
    sys.exit(1)

print()
print("="*60)
print("ТЕСТ ПРОЙДЕН УСПЕШНО!")
print("="*60)


