#!/usr/bin/env python3
"""Скрипт для обучения двухэтапной модели."""

import argparse
import sys
from pathlib import Path

# Добавляем корневую директорию проекта в путь
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.training.pipeline import TrainingPipeline
from src.utils.logging import setup_logger

def main():
    parser = argparse.ArgumentParser(description='Обучение двухэтапной модели')
    parser.add_argument(
        '--experiment',
        type=str,
        required=True,
        help='Имя эксперимента (например, exp_first_stage_v01)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Путь к конфигу эксперимента (если не указан, используется configs/experiments/{experiment}.yaml)'
    )
    parser.add_argument(
        '--stage1-only',
        action='store_true',
        help='Обучить только Stage 1, пропустить Stage 2'
    )
    
    args = parser.parse_args()
    
    # Определяем путь к конфигу
    if args.config:
        config_path = args.config
    else:
        config_path = f"configs/experiments/{args.experiment}.yaml"
    
    # Проверяем существование конфига
    if not Path(config_path).exists():
        print(f"Ошибка: Конфиг не найден: {config_path}")
        print(f"Создайте конфиг в configs/experiments/{args.experiment}.yaml")
        sys.exit(1)
    
    # Настраиваем логгер
    logger = setup_logger(experiment_name=args.experiment)
    
    try:
        # Создаем пайплайн
        pipeline = TrainingPipeline(
            config_path=config_path,
            experiment_name=args.experiment
        )
        
        # Запускаем обучение
        pipeline.run(skip_stage2=args.stage1_only)
        
        # Финальное сообщение об успехе
        logger.info("")
        logger.info("=" * 80)
        logger.info("✓ ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
        logger.info("=" * 80)
        logger.info("")
        
    except KeyboardInterrupt:
        logger.warning("")
        logger.warning("=" * 80)
        logger.warning("⚠ ОБУЧЕНИЕ ПРЕРВАНО ПОЛЬЗОВАТЕЛЕМ")
        logger.warning("=" * 80)
        logger.warning("")
        sys.exit(130)  # Стандартный код выхода для Ctrl+C
    except Exception as e:
        logger.error("")
        logger.error("=" * 80)
        logger.error("✗ ОШИБКА ПРИ ОБУЧЕНИИ")
        logger.error("=" * 80)
        logger.error(f"Тип ошибки: {type(e).__name__}")
        logger.error(f"Сообщение: {str(e)}")
        logger.error("")
        logger.error("Трассировка:")
        logger.error("", exc_info=True)
        logger.error("=" * 80)
        logger.error("")
        sys.exit(1)

if __name__ == "__main__":
    main()

