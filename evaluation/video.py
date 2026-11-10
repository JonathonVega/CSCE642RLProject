"""Stream environment frames to MP4 without retaining whole episodes in RAM."""
from pathlib import Path
import gymnasium as gym
import csv


class EpisodeVideo(gym.Wrapper):
    def __init__(self, env, folder, diagnostics=False):
        super().__init__(env)
        import imageio.v2 as imageio
        import imageio_ffmpeg
        imageio_ffmpeg.get_ffmpeg_exe()
        self.imageio = imageio
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.writer = None
        self.episode_index = 0
        self.videos = []
        self.diagnostics = diagnostics
        self.trace = None

    def finish(self):
        if self.trace is not None:
            self.trace.close()
            self.trace = None
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def capture(self):
        frame = self.env.render()
        if frame is None:
            raise RuntimeError('Video recording requires rgb_array frames.')
        if self.diagnostics:
            from evaluation.diagnostics import render_diagnostics
            data = self.env.get_wrapper_attr('diagnostic_data')()
            row = {k: data[k] for k in ['step', 'action', 'speed', 'return_', 'coverage']}
            row.update({f'ray_{i}': float(v) for i, v in enumerate(data['state'][:13])})
            row['speed_input'] = float(data['state'][-1])
            row.update(data.get('recovery', {}))
            if self.trace.tell() == 0:
                self.trace_writer = csv.DictWriter(self.trace, fieldnames=list(row))
                self.trace_writer.writeheader()
            self.trace_writer.writerow(row)
            frame = render_diagnostics(frame, data)
        self.writer.append_data(frame)

    def reset(self, *, seed=None, options=None):
        self.finish()
        observation, info = self.env.reset(seed=seed, options=options)
        name = f'episode-{self.episode_index:03d}-seed-{seed}.mp4'
        self.writer = self.imageio.get_writer(str(self.folder / name), format='FFMPEG',
                         fps=self.metadata.get('render_fps', 50), codec='libx264',
                         pixelformat='yuv420p', macro_block_size=2)
        self.videos.append(dict(episode=self.episode_index, env_seed=seed,
                               file=f'videos/{name}'))
        if self.diagnostics:
            trace_path = self.folder / name.replace('.mp4', '-trace.csv')
            self.trace = trace_path.open('w', newline='', encoding='utf-8')
            self.videos[-1]['trace'] = f'videos/{trace_path.name}'
        self.episode_index += 1
        self.capture()
        return observation, info

    def step(self, action):
        transition = self.env.step(action)
        self.capture()
        if transition[2] or transition[3]:
            self.finish()
        return transition

    def close(self):
        try:
            self.finish()
        finally:
            self.env.close()
