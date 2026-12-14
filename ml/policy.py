import json
from pathlib import Path

from stable_baselines3 import PPO

from ml.config import EnvConfig
from ml.env import normalize_obs, to_physical_action


class PolicyController:
    def __init__(self, model_dir, cfg=None):
        """Обученная PPO-сеть как регулятор: obs в СИ → нормировка → сеть без шума → команда в СИ."""
        model_dir = Path(model_dir)
        if cfg is None:
            meta = json.loads((model_dir / 'meta.json').read_text())
            cfg = EnvConfig.from_dict(meta['cfg'])
        self.cfg = cfg

        self.model = PPO.load(model_dir / 'model.zip', device='cpu')

    def reset(self, scenario):
        pass

    def act(self, obs_phys):
        # нормировать → predict без шума → в физические единицы, вернуть
        obs_norm = normalize_obs(obs_phys, self.cfg)
        action, _ = self.model.predict(obs_norm, deterministic=True)
        return to_physical_action(action, self.cfg)