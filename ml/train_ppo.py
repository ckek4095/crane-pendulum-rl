import argparse
import dataclasses
import json
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from ml.config import EnvConfig
from ml.env import CraneEnv
from ml.checkpoint import BestSnapshot
from ml.console_log import make_logger


def train(cfg, seed, timesteps, out_dir, n_envs=8, log_std_init=0.0, learning_rate=3e-4, eval_every=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_vec_env(CraneEnv, n_envs=n_envs, seed=seed, env_kwargs={'cfg': cfg})

    model = PPO('MlpPolicy', env, policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=log_std_init),
                n_steps=2048, batch_size=256, gamma=0.995, seed=seed, verbose=1, device='cpu', learning_rate=learning_rate)

    model.set_logger(make_logger(out_dir))     # понятная таблица в консоль + progress.csv
    start = time.perf_counter()

    callback = None
    if eval_every:
        callback = BestSnapshot(cfg, out_dir, every=eval_every, meta={'seed':seed, 'log_std_init':log_std_init, 'learning_rate':learning_rate})

    model.learn(total_timesteps=timesteps, callback=callback)
    seconds = time.perf_counter() - start

    model.save(out_dir / 'model.zip')

    meta = {
        'seed': seed, 'timesteps': timesteps, 'integrator': cfg.integrator, 'sim_dt': cfg.sim_dt, 'train_seconds': seconds, 'log_std_init': log_std_init,
        'learning_rate': learning_rate, 'cfg': dataclasses.asdict(cfg),  # ВЕСЬ конфиг: веса награды, штраф, пределы…
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    return out_dir

def main(argv=None):
    p = argparse.ArgumentParser(description='Обучение PPO на CraneEnv')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--integrator', default='rk4')
    p.add_argument('--sim-dt', type=float, default=0.01)
    p.add_argument('--timesteps', type=int, default=1_000_000)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--out', required=True)
    p.add_argument('--reward-weights', nargs=6, type=float, default=EnvConfig().reward_weights)
    p.add_argument('--reward-abs-weights', nargs=6, type=float, default=EnvConfig().reward_abs_weights)
    p.add_argument('--action-weight', type=float, default=EnvConfig().action_weight)
    p.add_argument('--violation-penalty', type=float, default=EnvConfig().violation_penalty)
    p.add_argument('--goal-bonus', type=float, default=EnvConfig().goal_bonus)
    p.add_argument('--bell-bonus', type=float, default=EnvConfig().bell_bonus)
    p.add_argument('--bell-len-bonus', type=float, default=EnvConfig().bell_len_bonus)
    p.add_argument('--random-start-prob', type=float, default=EnvConfig().random_start_prob)
    p.add_argument('--log-std-init', type=float, default=0.0)
    p.add_argument('--obs-scale', nargs=6, type=float, default=EnvConfig().obs_scale)
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=100_000)




    args = p.parse_args(argv)
    cfg = EnvConfig(integrator=args.integrator, sim_dt=args.sim_dt, reward_weights=tuple(args.reward_weights),
                    reward_abs_weights=tuple(args.reward_abs_weights), action_weight=args.action_weight,
                    violation_penalty=args.violation_penalty, random_start_prob=args.random_start_prob,
                    obs_scale=args.obs_scale, goal_bonus=args.goal_bonus, bell_bonus=args.bell_bonus, bell_len_bonus=args.bell_len_bonus)

    train(cfg, seed=args.seed, timesteps=args.timesteps, out_dir=args.out, n_envs=args.n_envs, log_std_init=args.log_std_init,
          learning_rate=args.learning_rate, eval_every=args.eval_every)

if __name__ == '__main__':
    main()

