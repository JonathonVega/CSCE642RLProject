"""Shared real-time Trackmania adapter for NEAT, PPO and DQN."""
from functools import partial
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
import numpy as np

INPUT_SIZE = 83
NEAT_CONFIG = 'neat_trackmania.ini'
DATA = Path.home() / 'TmrlData'
ACTION_NAMES = [f'{steering}_{pedal}' for steering in ('left','center','right')
                for pedal in ('coast','gas','brake')]
# TMRL uses gas, brake, steering. Indices match CarRacing's abstract choices.
CONTROLS = np.array([(gas,brake,steer) for steer in (-1,0,1)
                     for gas,brake in ((0,0),(1,0),(0,1))], dtype=np.float32)


class TrackSpec(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


SPEC = TrackSpec(**json.loads((Path(__file__).resolve().parents[1] /
                               'configs/trackmania.json').read_text()))


def live_config():
    cfg = json.loads((DATA/'config/config.json').read_text())
    if cfg['ENV']['RTGYM_INTERFACE'] != 'TM20LIDAR' or cfg['ENV']['IMG_HIST_LEN'] != 4:
        raise ValueError('Configure lidar observations with four frames before running.')
    if cfg['ENV']['RTGYM_CONFIG']['act_buf_len'] != 2 or not cfg['VIRTUAL_GAMEPAD']:
        raise ValueError('Trackmania requires two buffered controls and virtual gamepad enabled.')
    receipt = json.loads((DATA/'reward/project_recording.json').read_text())
    digest = hashlib.sha256((DATA/'reward/reward.pkl').read_bytes()).hexdigest()
    if receipt['track'] != SPEC.track or receipt['sha256'] != digest:
        raise ValueError(f'Load and record map {SPEC.track} before running.')
    return cfg, digest


def encode(observation):
    if len(observation) != 4:
        raise ValueError('Expected speed, lidar history and two previous controls.')
    speed = np.asarray(observation[0], dtype=np.float32).reshape(-1)
    lidar = np.asarray(observation[1], dtype=np.float32).reshape(-1)
    actions = [np.asarray(a,dtype=np.float32).reshape(-1) for a in observation[2:]]
    if speed.size != 1 or lidar.size != 76 or any(a.size != 3 for a in actions):
        raise ValueError('Trackmania observation shapes differ from the agreed 83-input contract.')
    return np.concatenate([np.clip(speed/1000,0,1), np.clip(lidar/500,0,1),
                           *(np.clip(a,-1,1) for a in actions)]).astype(np.float32)


def telemetry_interface():
    # Lazy import avoids initializing game hooks for help and unit tests.
    from tmrl.custom.tm.tm_gym_interfaces import TM2020InterfaceLidar

    class FinishTelemetry(TM2020InterfaceLidar):
        def grab_lidar_speed_and_data(self):
            lidar, speed, data = super().grab_lidar_speed_and_data()
            self.project_finished = bool(data[8])
            return lidar, speed, data

        def get_obs_rew_terminated_info(self):
            obs, reward, terminated, info = super().get_obs_rew_terminated_info()
            info['lap_finished'] = self.project_finished
            return obs, reward, terminated, info

    return FinishTelemetry


class TrackmaniaAdapter(gym.Wrapper):
    def __init__(self, render=False, max_episode_steps=None):
        if max_episode_steps is not None and max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive.")
        cfg, self.reward_sha256 = live_config()
        import tmrl.config.config_constants as constants
        from tmrl.config.config_objects import CONFIG_DICT
        from tmrl.envs import GenericGymEnv
        config = dict(CONFIG_DICT)
        config['interface'] = partial(telemetry_interface(), img_hist_len=4, gamepad=True)
        config['interface_kwargs'] = dict(config.get('interface_kwargs', {}))
        config['ep_max_length'] = SPEC.max_episode_steps if max_episode_steps is None else max_episode_steps
        super().__init__(GenericGymEnv(id=constants.RTGYM_VERSION, gym_kwargs={'config':config}))
        self.action_space = gym.spaces.Discrete(9)
        self.observation_space = gym.spaces.Box(
            np.array([0]*77+[-1]*6,dtype=np.float32), np.ones(83,dtype=np.float32))

    def reset(self, *, seed=None, options=None):
        # Seeds do not select Trackmania maps. The user loads the map in the game.
        obs, info = self.env.reset()
        return encode(obs), info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid action {action}')
        obs, reward, terminated, truncated, info = self.env.step(CONTROLS[int(action)].copy())
        if terminated or truncated:
            self.env.unwrapped.wait()
        return encode(obs), reward, terminated, truncated, info

    def close(self):
        try:
            base = self.env.unwrapped
            if getattr(base.interface, 'initialized', False):
                base.wait()
                base.interface.send_control(np.zeros(3,dtype=np.float32))
        finally:
            self.env.close()


def make_environment(render=False, max_episode_steps=None):
    return TrackmaniaAdapter(render, max_episode_steps=max_episode_steps)


def success(steps, terminated, truncated, info):
    return bool(info.get('lap_finished',False))


def check_protocol(checkpoint):
    if checkpoint.get('protocol') != SPEC.to_dict():
        raise ValueError('Checkpoint does not match the Trackmania observation/action/track protocol.')
