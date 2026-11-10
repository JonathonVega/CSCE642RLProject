"""Diagnostic imagery only: never modifies the policy observation."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from environments.carracing import ANGLES, DISTANCES, RAY_X, RAY_Y, VALID, SPEC


def render_diagnostics(frame, data):
    rgb = data['image']
    road = (np.ptp(rgb.astype(float), axis=2) < 20) & (rgb.mean(axis=2) > 50) & (rgb.mean(axis=2) < 200)
    if 'recovery_mask' in data:
        road = np.pad(data['recovery_mask'], ((0,12),(0,0)))
    mask = np.repeat((road.astype(np.uint8) * 200)[..., None], 3, axis=2)
    recovery = data.get('recovery')
    canvas = Image.new('RGB', (1200, 660 if recovery else 600), '#101820')
    canvas.paste(Image.fromarray(frame).resize((600, 400)), (0, 0))
    font = ImageFont.load_default(size=16)
    draw = ImageDraw.Draw(canvas)
    draw.text((610, 5), 'Actual 96x96 observation + rays', font=font, fill='white')
    draw.text((905, 5), 'Road mask used by detector', font=font, fill='white')
    for x, picture in [(605, rgb), (905, mask)]:
        tile = Image.fromarray(picture).resize((288, 288), Image.Resampling.NEAREST)
        td = ImageDraw.Draw(tile)
        for i, value in enumerate(data['state'][:13]):
            end = int(round(float(value) * 60))
            points = [(int(px)*3, int(py)*3) for px, py, dist, valid in
                      zip(RAY_X[i], RAY_Y[i], DISTANCES, VALID[i]) if valid and dist <= end]
            if points:
                td.line([(48*3, 65*3), *points], fill='#ffd54a', width=1)
                ex, ey = points[-1]
                td.ellipse((ex-2, ey-2, ex+2, ey+2), fill='#ff4040')
        td.ellipse((142,193,146,197), fill='#00ffff')
        if recovery:
            for row in range(6):
                for col in range(8):
                    td.rectangle((col*36, row*42, (col+1)*36, (row+1)*42), outline='#4060a0')
            if recovery['road_visible']:
                nx, ny = recovery['nearest_x']*95*3, recovery['nearest_y']*83*3
                td.ellipse((nx-5, ny-5, nx+5, ny+5), outline='#00ff88', width=2)
                td.line((144,195,nx,ny),fill='#00ff88',width=2)
        canvas.paste(tile, (x, 30))
    action = 'reset' if data['action'] is None else SPEC.actions[data['action']]
    lines = [f"Step {data['step']}   Last applied action: {action}",
             f"Speed: {data['speed']:.2f} simulator units/s   Input speed: {data['state'][-1]:.3f}",
             f"Episode return: {data['return_']:.2f}   Track coverage: {data['coverage']:.1%}",
             'Current post-step ranges (left to right):',
             ' '.join(f'{v:.2f}' for v in data['state'][:13]),
             'Yellow = ray to first rejected sample; red = endpoint; cyan = origin.',
             'Current observation informs NEXT action. Last action caused this frame.',
             'Mask excludes grass, car, and non-gray pixels; ranges are screen pixels / 60.']
    for i, line in enumerate(lines):
        draw.text((20, 410+i*22), line, font=font, fill='white')
    if recovery:
        draw.text((20, 595), f"V2: visible road={bool(recovery['road_visible'])}  nearest x={recovery['nearest_x']:.2f} y={recovery['nearest_y']:.2f} distance={recovery['nearest_distance']:.2f}", font=font, fill='#00ff88')
        draw.text((20, 620), 'Green = nearest visible road pixel; blue = 6x8 occupancy grid (HUD excluded).', font=font, fill='white')
    return np.asarray(canvas)
