"""Render actual engine states without opening a desktop window.

These are reproducible visualizations of the simulator, not desktop screenshots.
"""
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 110, 'savefig.dpi': 200})


def save_figure(fig, path):
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def font(size):
    for path in ('C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def snapshot(data):
    return {'food': data.food.asList(), 'capsules': list(data.capsules),
            'agents': [{'position': agent.getPosition(), 'scared': agent.scaredTimer,
                        'direction': agent.configuration.direction}
                       for agent in data.agentStates],
            'score': data.score, 'win': bool(data._win), 'lose': bool(data._lose)}


def render_frame(walls, state, title, subtitle='', tile=27):
    width, height = walls.width, walls.height
    margin, top = 22, 82
    image = Image.new('RGB', (max(600, width * tile + margin * 2), height * tile + top + 42), '#101827')
    draw = ImageDraw.Draw(image)
    draw.text((margin, 10), title, fill='#f3f6fc', font=font(20))
    draw.text((margin, 42), subtitle, fill='#b9c9e0', font=font(14))

    def center(pos):
        return margin + (pos[0] + .5) * tile, top + (height - pos[1] - .5) * tile

    for x in range(width):
        for y in range(height):
            cx, cy = center((x, y))
            box = (int(cx-tile/2), int(cy-tile/2), int(cx+tile/2), int(cy+tile/2))
            if walls[x][y]:
                draw.rounded_rectangle(box, radius=4, fill='#173766', outline='#427ff5', width=2)
    for pos in state['food']:
        cx, cy = center(pos)
        draw.ellipse((cx-2, cy-2, cx+2, cy+2), fill='#f8e4b0')
    for pos in state['capsules']:
        cx, cy = center(pos)
        draw.ellipse((cx-6, cy-6, cx+6, cy+6), fill='#f8e4b0')
    colors = ['#ffd438', '#ef6576', '#b877ed', '#5cddf0', '#f19a58']
    for index, agent in enumerate(state['agents']):
        if agent['position'] is None:
            continue
        cx, cy = center(agent['position'])
        r = tile * .38
        color = '#3a70e6' if index and agent['scared'] else colors[index % len(colors)]
        draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=color)
        if index == 0:
            direction = agent['direction']
            angle = {'East': 0, 'North': -math.pi/2, 'West': math.pi, 'South': math.pi/2}.get(direction, 0)
            draw.polygon([(cx, cy), (cx+r*math.cos(angle-.45), cy+r*math.sin(angle-.45)),
                          (cx+r*math.cos(angle+.45), cy+r*math.sin(angle+.45))], fill='#101827')
        else:
            for offset in (-r*.35, r*.35):
                draw.ellipse((cx+offset-2, cy-3, cx+offset+2, cy+2), fill='white')
    status = 'WIN' if state['win'] else 'LOSS' if state['lose'] else 'PLAYING'
    draw.text((margin, top + height*tile + 9),
              f"Score: {state['score']:.0f}     Food: {len(state['food'])}     {status}",
              fill='#f3f6fc', font=font(16))
    return image


class CaptureDisplay:
    """The same display interface as Berkeley graphics, with compact state capture."""
    def initialize(self, data, isBlue=False):
        self.walls = data.layout.walls
        self.states = [snapshot(data)]
        self.ticks = 0
        self.count = len(data.agentStates)

    def update(self, data):
        self.ticks += 1
        if self.ticks % self.count == 0 or data._win or data._lose:
            self.states.append(snapshot(data))

    def pause(self):
        pass

    def finish(self):
        pass

    def drawExpandedCells(self, cells):
        pass

    def save(self, dest, stem, title):
        # Keep the complete trajectory in JSON; sample long games only for the GIF.
        payload = {'renderer': 'Pillow rendering of actual Berkeley engine states',
                   'walls': self.walls.asList(), 'width': self.walls.width,
                   'height': self.walls.height, 'states': self.states}
        (dest / f'{stem}_replay.json').write_text(json.dumps(payload), encoding='utf-8')
        stride = max(1, math.ceil(len(self.states) / 150))
        indices = list(range(0, len(self.states)-1, stride)) + [len(self.states)-1]
        frames = [render_frame(self.walls, self.states[i], title,
                               f'Engine trajectory | turn {i} / {len(self.states)-1}') for i in indices]
        frames[0].save(dest / f'{stem}_start.png')
        frames[len(frames)//2].save(dest / f'{stem}_middle.png')
        frames[-1].save(dest / f'{stem}_final.png')
        frames[0].save(dest / f'{stem}.gif', save_all=True, append_images=frames[1:],
                       duration=[100 * stride] * (len(frames)-1) + [1500], loop=0)


def draw_maze(ax, walls, start, food, path, title, expanded=()):
    ax.set_facecolor('#111b2a')
    for x, y in walls.asList():
        ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor='#254983', edgecolor='#4775bf', lw=.3))
    if expanded:
        ax.scatter(*zip(*expanded), c=range(len(expanded)), cmap='Reds_r', s=12, alpha=.75, zorder=2)
    if food:
        ax.scatter(*zip(*food), c='#ffe6b3', s=10, zorder=3)
    if path:
        ax.plot(*zip(*path), color='#61e3bd', lw=1.7, alpha=.9, zorder=4)
        ax.scatter(*path[-1], marker='*', s=90, c='#61e3bd', zorder=5)
    ax.scatter(*start, c='#ffd438', s=55, zorder=6)
    ax.set(xlim=(-.5, walls.width-.5), ylim=(-.5, walls.height-.5), aspect='equal', title=title)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_grid(ax, mdp, agent, title):
    from matplotlib.colors import Normalize
    grid = mdp.grid
    states = [s for s in mdp.getStates() if isinstance(s, tuple)]
    values = [agent.getValue(s) for s in states]
    norm = Normalize(vmin=min(min(values), 0), vmax=max(max(values), .001))
    for x in range(grid.width):
        for y in range(grid.height):
            cell = grid[x][y]
            if cell == '#':
                color = '#283344'
            else:
                color = plt.colormaps['YlGnBu'](norm(agent.getValue((x, y))))
            ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=color, edgecolor='#cad2de', lw=1))
            if cell == '#':
                continue
            value = agent.getValue((x, y))
            textcolor = 'white' if norm(value) > .6 else '#172036'
            ax.text(x, y+.23, f'{value:.2f}', ha='center', va='center', fontsize=9, color=textcolor)
            action = agent.getPolicy((x, y))
            vector = {'north': (0,.22), 'south': (0,-.22), 'west': (-.22,0), 'east': (.22,0)}.get(action)
            if vector:
                ax.arrow(x, y-.08, *vector, width=.015, head_width=.13, color=textcolor, length_includes_head=True)
            elif action == 'exit':
                ax.text(x, y-.14, f'exit {cell:+}', ha='center', va='center', fontsize=9, color=textcolor)
            if cell == 'S':
                ax.text(x-.42, y-.39, 'S', fontsize=9, color=textcolor, weight='bold')
    ax.set(xlim=(-.5, grid.width-.5), ylim=(-.5, grid.height-.5), aspect='equal', title=title)
    ax.set_xticks(range(grid.width))
    ax.set_yticks(range(grid.height))


def grade_figure(summary, dest):
    fig, ax = plt.subplots(figsize=(9, 4))
    questions = summary['questions']
    xs = list(range(len(questions)))
    ax.bar(xs, [q['maximum'] for q in questions], color='#e0e7f2', width=.75, label='Maximum base credit')
    ax.bar(xs, [q['earned'] for q in questions], color='#267eac', width=.5, label='Earned (including extra credit)')
    for i, q in enumerate(questions):
        ax.text(i, max(q['maximum'], q['earned'])+.12, f"{q['earned']}/{q['maximum']}", ha='center')
    ax.set_xticks(xs, [q['question'].upper() for q in questions])
    ax.set_ylim(0, max(q['earned'] for q in questions)+1.6)
    ax.set_ylabel('Technical points')
    ax.set_title(f"Project {summary['project']} | Official local autograder: {summary['earned']}/{summary['maximum']}")
    ax.legend(loc='upper left', fontsize=8)
    fig.text(.5, -.01, 'Source: autograder.log | Online AI reflection is separate.', ha='center', fontsize=9)
    save_figure(fig, dest / 'autograder_scores.png')
