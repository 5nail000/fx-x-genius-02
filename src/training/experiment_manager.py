"""Управление экспериментами и снэпшотами."""

import json
import shutil
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class ExperimentManager:
    """Менеджер для управления экспериментами."""
    
    def __init__(self, experiments_dir: str = "experiments"):
        """
        Инициализирует менеджер экспериментов.
        
        Args:
            experiments_dir: Директория с экспериментами
        """
        self.experiments_dir = Path(experiments_dir)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"ExperimentManager инициализирован: {self.experiments_dir}")
    
    def create_experiment(
        self,
        experiment_name: str,
        config_path: str
    ) -> Path:
        """
        Создает папку эксперимента и копирует конфиг.
        
        Args:
            experiment_name: Имя эксперимента
            config_path: Путь к конфигу эксперимента
        
        Returns:
            Path к папке эксперимента
        """
        experiment_dir = self.experiments_dir / experiment_name
        
        if experiment_dir.exists():
            logger.warning(f"Эксперимент {experiment_name} уже существует")
        else:
            experiment_dir.mkdir(parents=True, exist_ok=True)
            
            # Создаем поддиректории
            (experiment_dir / "models").mkdir(exist_ok=True)
            (experiment_dir / "metrics").mkdir(exist_ok=True)
            (experiment_dir / "logs").mkdir(exist_ok=True)
            (experiment_dir / "snapshots").mkdir(exist_ok=True)
            
            logger.info(f"Создана папка эксперимента: {experiment_dir}")
        
        # Копируем конфиг
        config_file = Path(config_path)
        if config_file.exists():
            shutil.copy(config_file, experiment_dir / "config.yaml")
            logger.info(f"Конфиг скопирован в {experiment_dir / 'config.yaml'}")
        else:
            logger.warning(f"Конфиг не найден: {config_path}")
        
        return experiment_dir
    
    def create_snapshot(
        self,
        experiment_name: str,
        snapshot_name: str,
        description: str = "",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Path:
        """
        Создает снэпшот текущего состояния эксперимента.
        
        Args:
            experiment_name: Имя эксперимента
            snapshot_name: Имя снэпшота
            description: Описание снэпшота
            metadata: Дополнительные метаданные
        
        Returns:
            Path к файлу снэпшота
        """
        experiment_dir = self.experiments_dir / experiment_name
        snapshots_dir = experiment_dir / "snapshots"
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        
        snapshot_data = {
            'snapshot_name': snapshot_name,
            'description': description,
            'created_at': datetime.now().isoformat(),
            'experiment_name': experiment_name,
            'models': {
                'stage1': (experiment_dir / "models" / "stage1_model.joblib").exists(),
                'stage2': (experiment_dir / "models" / "stage2_model.joblib").exists()
            },
            'metadata': metadata or {}
        }
        
        snapshot_path = snapshots_dir / f"snapshot_{snapshot_name}.json"
        with open(snapshot_path, 'w', encoding='utf-8') as f:
            json.dump(snapshot_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Снэпшот создан: {snapshot_path}")
        
        return snapshot_path
    
    def load_snapshot(
        self,
        experiment_name: str,
        snapshot_name: str
    ) -> Dict[str, Any]:
        """
        Загружает снэпшот эксперимента.
        
        Args:
            experiment_name: Имя эксперимента
            snapshot_name: Имя снэпшота
        
        Returns:
            Словарь с данными снэпшота
        """
        experiment_dir = self.experiments_dir / experiment_name
        snapshot_path = experiment_dir / "snapshots" / f"snapshot_{snapshot_name}.json"
        
        if not snapshot_path.exists():
            raise FileNotFoundError(f"Снэпшот не найден: {snapshot_path}")
        
        with open(snapshot_path, 'r', encoding='utf-8') as f:
            snapshot_data = json.load(f)
        
        logger.info(f"Снэпшот загружен: {snapshot_path}")
        
        return snapshot_data
    
    def list_experiments(self) -> list:
        """
        Возвращает список всех экспериментов.
        
        Returns:
            Список имен экспериментов
        """
        experiments = [d.name for d in self.experiments_dir.iterdir() if d.is_dir()]
        return sorted(experiments)
    
    def list_snapshots(self, experiment_name: str) -> list:
        """
        Возвращает список снэпшотов эксперимента.
        
        Args:
            experiment_name: Имя эксперимента
        
        Returns:
            Список имен снэпшотов
        """
        experiment_dir = self.experiments_dir / experiment_name
        snapshots_dir = experiment_dir / "snapshots"
        
        if not snapshots_dir.exists():
            return []
        
        snapshots = [
            f.stem.replace('snapshot_', '')
            for f in snapshots_dir.glob('snapshot_*.json')
        ]
        
        return sorted(snapshots)
    
    def save_metrics(
        self,
        experiment_name: str,
        stage: int,
        metrics: Dict[str, Any]
    ):
        """
        Сохраняет метрики эксперимента.
        
        Args:
            experiment_name: Имя эксперимента
            stage: Номер стадии (1 или 2)
            metrics: Словарь с метриками
        """
        experiment_dir = self.experiments_dir / experiment_name
        metrics_dir = experiment_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        
        metrics_path = metrics_dir / f"stage{stage}_metrics.json"
        
        metrics_data = {
            'stage': stage,
            'created_at': datetime.now().isoformat(),
            'metrics': metrics
        }
        
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Метрики Stage {stage} сохранены: {metrics_path}")

