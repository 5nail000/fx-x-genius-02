"""Загрузка и валидация конфигурационных файлов."""

import yaml
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Ошибка загрузки или валидации конфига."""
    pass


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Загружает конфигурационный файл.
    
    Args:
        config_path: Путь к YAML файлу конфигурации
    
    Returns:
        Словарь с конфигурацией
    
    Raises:
        ConfigError: Если файл не найден или невалиден
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise ConfigError(f"Конфигурационный файл не найден: {config_path}")
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        if config is None:
            raise ConfigError(f"Конфигурационный файл пуст: {config_path}")
        
        logger.info(f"Конфигурация загружена из {config_path}")
        return config
    
    except yaml.YAMLError as e:
        raise ConfigError(f"Ошибка парсинга YAML: {str(e)}")
    except Exception as e:
        raise ConfigError(f"Ошибка загрузки конфига: {str(e)}")


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Валидирует конфигурацию.
    
    Args:
        config: Словарь с конфигурацией
    
    Returns:
        True если конфиг валиден
    
    Raises:
        ConfigError: Если конфиг невалиден
    """
    required_sections = ['experiment', 'data', 'stage1', 'stage2']
    
    for section in required_sections:
        if section not in config:
            raise ConfigError(f"Отсутствует обязательная секция: {section}")
    
    # Валидация секции experiment
    if 'name' not in config['experiment']:
        raise ConfigError("Отсутствует поле experiment.name")
    
    # Валидация секции data
    required_data_fields = ['symbol', 'timeframe', 'data_days']
    for field in required_data_fields:
        if field not in config['data']:
            raise ConfigError(f"Отсутствует поле data.{field}")
    
    # Валидация stage1 и stage2
    for stage in ['stage1', 'stage2']:
        if 'features' not in config[stage]:
            raise ConfigError(f"Отсутствует секция {stage}.features")
        if 'model' not in config[stage]:
            raise ConfigError(f"Отсутствует секция {stage}.model")
    
    logger.info("Конфигурация валидна")
    return True

