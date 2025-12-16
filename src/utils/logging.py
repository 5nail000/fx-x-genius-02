"""Настройка логирования для проекта."""

import logging
import os
from datetime import datetime
from pathlib import Path


def setup_logger(
    experiment_name: str = None,
    log_level: str = "INFO",
    log_to_file: bool = True,
    log_to_console: bool = True
) -> logging.Logger:
    """
    Настраивает логгер для проекта.
    
    Все выводы через логгер, всегда начинаются с времени.
    
    Args:
        experiment_name: Имя эксперимента (если указан, логи в experiments/{name}/logs/)
        log_level: Уровень логирования (DEBUG, INFO, WARNING, ERROR)
        log_to_file: Писать ли в файл
        log_to_console: Писать ли в консоль
    
    Returns:
        Настроенный логгер
    """
    # Используем корневой логгер для глобального логирования всех модулей
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Очищаем существующие handlers
    logger.handlers.clear()
    
    # Формат: время - уровень - сообщение
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Handler для консоли
    if log_to_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # Handler для файла
    if log_to_file:
        if experiment_name:
            # Логи в папку эксперимента
            log_dir = Path(f"experiments/{experiment_name}/logs")
        else:
            # Логи в общую папку
            log_dir = Path("logs")
        
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Имя файла с временной меткой
        log_filename = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # Используем временный логгер для вывода информации о файле
        temp_logger = logging.getLogger('setup')
        temp_logger.setLevel(logging.INFO)
        temp_logger.addHandler(console_handler if log_to_console else logging.NullHandler())
        temp_logger.info(f"Логирование в файл: {log_filename}")
        temp_logger.handlers.clear()
    
    return logger

