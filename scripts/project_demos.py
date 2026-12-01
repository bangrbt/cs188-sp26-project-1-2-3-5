"""Experiments using the submitted algorithms and unmodified Berkeley engines.

Each project must run in a separate process: their modules share names.
"""
import contextlib
import csv
import json
import math
import random
import statistics
import time

import matplotlib.pyplot as plt
from artifact_graphics import (CaptureDisplay, draw_grid, draw_maze, grade_figure,
                               save_figure)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def table_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def initial_state(name, ghosts=0):
    import layout
    from pacman import GameState
    board = layout.getLayout(name)
    if board is None:
        raise ValueError(f'Layout not found: {name}')
    state = GameState()
    state.initialize(board, ghosts)
    return state


def positions(start, actions):
    from game import Actions
    path = [start]
    x, y = start
    for action in actions:
        dx, dy = Actions.directionToVector(action)
        x, y = int(x+dx), int(y+dy)
        path.append((x, y))
    return path


def search_demo(dest, seed):
    import search
    import searchAgents as agents
    results = []
    plots = []
    for name, algorithm, heuristic in [('DFS', search.dfs, None), ('BFS', search.bfs, None),
                                       ('UCS', search.ucs, None),
                                       ('A* Manhattan', search.astar, agents.manhattanHeuristic)]:
        state = initial_state('mediumMaze')
        problem = agents.PositionSearchProblem(state, visualize=False)
        start = time.perf_counter()
        actions = algorithm(problem) if heuristic is None else algorithm(problem, heuristic)
        duration = time.perf_counter() - start
        path = positions(state.getPacmanPosition(), actions)
        assert path[-1] == problem.goal and problem.getCostOfActions(actions) < 999999
        row = {'layout': 'mediumMaze', 'algorithm': name, 'steps': len(actions),
               'cost': problem.getCostOfActions(actions), 'expanded': problem._expanded,
               'seconds': duration}
        results.append(row)
        plots.append((state, path, problem._visitedlist, row))
    assert len({r['steps'] for r in results if r['algorithm'] != 'DFS'}) == 1
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, (state, path, expanded, row) in zip(axes.flat, plots):
        draw_maze(ax, state.getWalls(), path[0], state.getFood().asList(), path,
                  f"{row['algorithm']} | {row['steps']} steps | {row['expanded']} expanded", expanded)
    fig.suptitle('Project 1 | Same maze, different frontier strategies', fontsize=17)
    fig.text(.5, .01, 'Yellow: start | green: returned path | red: expanded cells', ha='center')
    save_figure(fig, dest / 'search_paths.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = [r['algorithm'] for r in results]
    for ax, key, title in zip(axes, ['steps', 'expanded'], ['Path length', 'Expanded states']):
        bars = ax.bar(labels, [r[key] for r in results], color=['#b57bba', '#427bd0', '#43a3aa', '#40ae86'])
        ax.bar_label(bars, padding=3)
        ax.set_title(title)
        ax.set_ylim(0, max(r[key] for r in results)*1.17)
    save_figure(fig, dest / 'search_comparison.png')

    # The same UCS algorithm with two exponential cost functions.
    weighted = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, label, costfn in zip(axes, ['Prefer East: 0.5^x', 'Prefer West: 2^x'],
                                [lambda p: .5**p[0], lambda p: 2**p[0]]):
        state = initial_state('mediumMaze')
        problem = agents.PositionSearchProblem(state, costFn=costfn, visualize=False)
        actions = search.ucs(problem)
        cost = problem.getCostOfActions(actions)
        path = positions(state.getPacmanPosition(), actions)
        weighted.append({'cost_function': label, 'steps': len(actions), 'cost': cost,
                         'expanded': problem._expanded})
        draw_maze(ax, state.getWalls(), path[0], state.getFood().asList(), path,
                  f'{label}\n{len(actions)} steps | cost {cost:.6g}')
    save_figure(fig, dest / 'weighted_ucs.png')

    heuristic_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, name, cls, heuristic in zip(axes, ['mediumCorners', 'trickySearch'],
                                      [agents.CornersProblem, agents.FoodSearchProblem],
                                      [agents.cornersHeuristic, agents.foodHeuristic]):
        state = initial_state(name)
        problem = cls(state)
        before = time.perf_counter()
        actions = search.astar(problem, heuristic)
        elapsed = time.perf_counter()-before
        end = problem.getStartState()
        for action in actions:
            end = next(s for s, a, c in problem.getSuccessors(end) if a == action)
        # Validation also increments _expanded; report only the actual search count.
        expanded = problem._expanded-len(actions)
        assert problem.isGoalState(end)
        row = {'layout': name, 'algorithm': 'A*', 'steps': len(actions),
               'expanded': expanded, 'seconds': elapsed}
        heuristic_rows.append(row)
        path = positions(state.getPacmanPosition(), actions)
        dump(dest / f'{name}_path.json', {'actions': actions, 'positions': path, **row})
        draw_maze(ax, state.getWalls(), path[0], state.getFood().asList(), path,
                  f'{name} | {len(actions)} steps | {expanded} expanded')
    save_figure(fig, dest / 'corners_food_paths.png')

    import pacman
    import ghostAgents
    import layout
    for stem, name, agent in [('astar_food', 'trickySearch', agents.AStarFoodSearchAgent()),
                              ('closest_dot', 'bigSearch', agents.ClosestDotSearchAgent())]:
        display = CaptureDisplay()
        games = pacman.runGames(layout.getLayout(name), agent, [], display, 1, False)
        assert games[0].state.isWin()
        display.save(dest, stem, f'Project 1 | {stem} | {name}')
        results.append({'layout': name, 'algorithm': stem, 'steps': len(games[0].moveHistory),
                        'cost': len(games[0].moveHistory), 'expanded': None, 'seconds': None})
    dump(dest / 'weighted_ucs.json', weighted)
    table_csv(dest / 'search_metrics.csv', results)
    dump(dest / 'mediumMaze_paths.json', [{'metrics': r, 'positions': p} for s, p, e, r in plots])
    return {'seed': seed, 'position_search': results, 'weighted_ucs': weighted,
            'heuristic_search': heuristic_rows}


@contextlib.contextmanager
def count_successors():
    from pacman import GameState
    original = GameState.generateSuccessor
    counter = [0]
    def counted(state, agent, action):
        counter[0] += 1
        return original(state, agent, action)
    GameState.generateSuccessor = counted
    try:
        yield counter
    finally:
        GameState.generateSuccessor = original


def multiagent_demo(dest, seed):
    import ghostAgents
    import layout
    import multiAgents as agents
    import pacman
    import textDisplay
    rows = []
    for depth in (1, 2, 3):
        for cls in (agents.MinimaxAgent, agents.AlphaBetaAgent, agents.ExpectimaxAgent):
            state = initial_state('minimaxClassic', 3)
            agent = cls(depth=str(depth))
            before = time.perf_counter()
            with count_successors() as counter:
                action = agent.getAction(state)
            rows.append({'agent': cls.__name__, 'depth': depth, 'action': action,
                         'successors': counter[0], 'seconds': time.perf_counter()-before})
    for depth in (1, 2, 3):
        mm, ab = [r for r in rows if r['depth'] == depth][:2]
        assert mm['action'] == ab['action'] and ab['successors'] <= mm['successors']
    table_csv(dest / 'tree_search.csv', rows)
    fig, ax = plt.subplots(figsize=(10, 4.7))
    colors = ['#547ed1', '#38aa94', '#d59453']
    for i, cls in enumerate((agents.MinimaxAgent, agents.AlphaBetaAgent, agents.ExpectimaxAgent)):
        counts = [r['successors'] for r in rows if r['agent'] == cls.__name__]
        ax.bar([d+(i-1)*.23 for d in (1, 2, 3)], counts, width=.23, label=cls.__name__, color=colors[i])
    ax.set(xticks=[1, 2, 3], xlabel='Depth (Pacman + all ghosts)', ylabel='generateSuccessor calls (log scale)',
           title='Project 2 | Search cost on the same minimaxClassic initial state', yscale='log')
    ax.legend()
    save_figure(fig, dest / 'tree_expansions.png')

    # Use exactly the same initial random seed for each agent in this experiment.
    trapped = []
    for cls in (agents.AlphaBetaAgent, agents.ExpectimaxAgent):
        random.seed(seed)
        board = layout.getLayout('trappedClassic')
        ghosts = [ghostAgents.RandomGhost(i+1) for i in range(board.getNumGhosts())]
        games = pacman.runGames(board, cls(depth='3'), ghosts, textDisplay.NullGraphics(), 20, False)
        trapped.append({'agent': cls.__name__, 'games': len(games),
                        'ghosts': len(ghosts), 'depth': 3,
                        'wins': sum(g.state.isWin() for g in games),
                        'average_score': statistics.mean(g.state.getScore() for g in games),
                        'scores': [g.state.getScore() for g in games]})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, label in zip(axes, ['wins', 'average_score'], ['Wins / 20', 'Mean score (all games)']):
        bars = ax.bar(['Alpha-Beta', 'Expectimax'], [r[key] for r in trapped], color=['#547ed1', '#38aa94'])
        ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set_title(label)
        ax.margins(y=.25)
    fig.suptitle(f'Project 2 | trappedClassic, depth 3, two random ghosts, seed {seed}')
    save_figure(fig, dest / 'trapped_comparison.png')

    demos = []
    for stem, name, agent in [('reflex', 'openClassic', agents.ReflexAgent()),
                              ('expectimax_better', 'smallClassic', agents.ExpectimaxAgent(evalFn='better', depth='2'))]:
        random.seed(seed)
        display = CaptureDisplay()
        games = pacman.runGames(layout.getLayout(name), agent, [ghostAgents.RandomGhost(1)], display, 1, False)
        display.save(dest, stem, f'Project 2 | {stem} | {name}')
        demos.append({'agent': stem, 'layout': name, 'score': games[0].state.getScore(),
                      'win': games[0].state.isWin(), 'turns': len(display.states)-1})
    return {'seed': seed, 'tree_search': rows, 'trapped_experiment': trapped, 'animations': demos}


def grid_state_data(mdp, agent):
    return [{'state': s, 'value': agent.getValue(s), 'policy': agent.getPolicy(s),
             'q_values': {a: agent.getQValue(s, a) for a in mdp.getPossibleActions(s)}}
            for s in mdp.getStates()]


def gridworld_demo(dest, seed):
    import analysis
    import gridworld
    from qlearningAgents import QLearningAgent
    from valueIterationAgents import ValueIterationAgent, PrioritizedSweepingValueIterationAgent
    book = gridworld.getBookGrid()
    snapshots = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, iterations in zip(axes, [1, 5, 100]):
        agent = ValueIterationAgent(book, iterations=iterations)
        snapshots.append({'iterations': iterations, 'states': grid_state_data(book, agent)})
        draw_grid(ax, book, agent, f'Batch value iteration | k={iterations}')
    save_figure(fig, dest / 'value_iteration.png')
    dump(dest / 'value_iteration.json', snapshots)

    policies = []
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    descriptions = ['Close exit, risk cliff', 'Close exit, avoid cliff', 'Far exit, risk cliff',
                    'Far exit, avoid cliff', 'Avoid all exits']
    for ax, suffix, description in zip(axes.flat, 'abcde', descriptions):
        discount, noise, living = getattr(analysis, f'question3{suffix}')()
        mdp = gridworld.getDiscountGrid()
        mdp.setNoise(noise)
        mdp.setLivingReward(living)
        agent = ValueIterationAgent(mdp, discount=discount)
        draw_grid(ax, mdp, agent, f'Q3{suffix} | {description}\nγ={discount}, noise={noise}, living={living}')
        policies.append({'question': f'3{suffix}', 'discount': discount, 'noise': noise,
                         'living_reward': living, 'states': grid_state_data(mdp, agent)})
    axes.flat[-1].axis('off')
    save_figure(fig, dest / 'discount_policies.png')
    dump(dest / 'discount_policies.json', policies)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    bridge_data = []
    for ax, noise in zip(axes, [.2, analysis.question2()[1]]):
        bridge = gridworld.getBridgeGrid()
        bridge.setNoise(noise)
        agent = ValueIterationAgent(bridge, discount=.9)
        draw_grid(ax, bridge, agent, f'BridgeGrid | γ=0.9 | noise={noise}')
        bridge_data.append({'noise': noise, 'states': grid_state_data(bridge, agent)})
    save_figure(fig, dest / 'bridge_policy.png')
    dump(dest / 'bridge_policy.json', bridge_data)

    # Compare planning convergence by the number of Bellman state backups.
    reference = ValueIterationAgent(book, iterations=200)
    state_count = sum(bool(book.getPossibleActions(s)) for s in book.getStates())
    convergence = []
    for budget in [1, 2, 3, 5, 10, 20, 50, 100]:
        batch = ValueIterationAgent(book, iterations=budget)
        sweep = PrioritizedSweepingValueIterationAgent(book, iterations=budget * state_count)
        error = lambda a: max(abs(a.getValue(s)-reference.getValue(s)) for s in book.getStates())
        convergence.append({'backups_budget': budget * state_count, 'batch_error': error(batch),
                            'prioritized_error': error(sweep)})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for key, label in [('batch_error', 'Batch VI'), ('prioritized_error', 'Prioritized sweeping')]:
        ax.plot([r['backups_budget'] for r in convergence], [r[key] for r in convergence], 'o-', label=label)
    ax.set(xscale='log', xlabel='Bellman backup budget (prioritized may stop early)',
           ylabel='Maximum absolute error vs VI(200)', title='Project 3 | Planning convergence on BookGrid')
    ax.legend()
    save_figure(fig, dest / 'prioritized_sweeping.png')

    # Train the generic QLearningAgent directly in the unmodified Gridworld environment.
    random.seed(seed)
    mdp = gridworld.getBookGrid()
    env = gridworld.GridworldEnvironment(mdp)
    q = QLearningAgent(actionFn=mdp.getPossibleActions, epsilon=.2, alpha=.3, gamma=.9, numTraining=500)
    returns = []
    snapshots = []
    for episode in range(500):
        env.reset()
        q.startEpisode()
        total = 0
        for step in range(1000):
            state = env.getCurrentState()
            if mdp.isTerminal(state):
                break
            action = q.getAction(state)
            successor, reward = env.doAction(action)
            q.observeTransition(state, action, successor, reward)
            total += reward
        else:
            raise RuntimeError('Gridworld episode reached 1000-step limit')
        q.stopEpisode()
        returns.append(total)
        if episode + 1 in (1, 50, 500):
            snapshots.append((episode+1, dict(q.qvalues)))
    assert q.alpha == 0 and q.epsilon == 0
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    saved_values = q.qvalues
    for ax, (episode, values) in zip(axes, snapshots):
        q.qvalues = values
        # util.Counter retains default zero access for unseen actions.
        import util
        q.qvalues = util.Counter(values)
        draw_grid(ax, mdp, q, f'Q-learning | {episode} training episodes')
    q.qvalues = saved_values
    save_figure(fig, dest / 'qlearning_gridworld.png')
    dump(dest / 'gridworld_qlearning.json', {'episode_returns': returns, 'states': grid_state_data(mdp, q)})
    return {'planning': convergence, 'qlearning_episodes': 500,
            'gridworld_last_50_mean_return': statistics.mean(returns[-50:])}


def learning_pacman_demo(dest, seed):
    import ghostAgents
    import layout
    import pacman
    import qlearningAgents
    import textDisplay
    results = []
    for name, cls, train_count, kwargs in [('tabular_smallGrid', qlearningAgents.PacmanQAgent, 2000, {}),
                                          ('approximate_mediumGrid', qlearningAgents.ApproximateQAgent, 50,
                                           {'extractor': 'SimpleExtractor'})]:
        random.seed(seed)
        board_name = 'smallGrid' if cls is qlearningAgents.PacmanQAgent else 'mediumGrid'
        agent = cls(numTraining=train_count, **kwargs)
        training_scores = []
        # Observe rewards via the normal engine final callback without altering learning.
        original_final = agent.final
        def final(state):
            training_scores.append(state.getScore())
            original_final(state)
        agent.final = final
        pacman.runGames(layout.getLayout(board_name), agent, [ghostAgents.RandomGhost(1)],
                       textDisplay.NullGraphics(), train_count, False, numTraining=train_count)
        del agent.final  # Restore inherited method for testing.
        assert agent.alpha == 0 and agent.epsilon == 0
        # Keep trained parameters for demonstration, with no need to retrain.
        if isinstance(agent, qlearningAgents.ApproximateQAgent):
            dump(dest / f'{name}_weights.json', dict(agent.getWeights()))
        else:
            import pickle
            with (dest / f'{name}_qtable.pkl').open('wb') as stream:
                pickle.dump(dict(agent.qvalues), stream, protocol=pickle.HIGHEST_PROTOCOL)
        games = pacman.runGames(layout.getLayout(board_name), agent, [ghostAgents.RandomGhost(1)],
                                textDisplay.NullGraphics(), 100, False)
        row = {'agent': name, 'layout': board_name, 'training_episodes': train_count,
               'test_games': 100, 'wins': sum(g.state.isWin() for g in games),
               'average_score': statistics.mean(g.state.getScore() for g in games),
               'scores': [g.state.getScore() for g in games],
               'training_scores': training_scores}
        results.append(row)
        # Capture the next test game, preserving the frozen parameters.
        display = CaptureDisplay()
        replay = pacman.runGames(layout.getLayout(board_name), agent, [ghostAgents.RandomGhost(1)], display, 1, False)
        display.save(dest, name, f'Project 3 | {name}')
        row['animation_score'] = replay[0].state.getScore()
        row['animation_win'] = replay[0].state.isWin()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, row in zip(axes, results):
        scores = row['training_scores']
        window = 100 if len(scores) > 100 else 5
        means = [statistics.mean(scores[i:i+window]) for i in range(0, len(scores), window)]
        xs = [min(i+window, len(scores)) for i in range(0, len(scores), window)]
        ax.plot(xs, means, 'o-', markersize=3, color='#388faf')
        ax.axhline(0, c='#b0b6c2', lw=1)
        ax.set(title=f"{row['agent']}\nTest: {row['wins']}/100 wins, mean {row['average_score']:.1f}",
               xlabel='Training episode', ylabel=f'Mean reward per block of {window}')
    save_figure(fig, dest / 'pacman_learning_curves.png')
    return results


def crawler_demo(dest, seed):
    # A no-op canvas keeps Berkeley's robot geometry and dynamics unchanged.
    # The real environment measures displacement rewards using moveArm/moveHand.
    import crawler
    from qlearningAgents import QLearningAgent
    class NullCanvas:
        def winfo_reqwidth(self): return 1000
        def winfo_reqheight(self): return 300
        def create_rectangle(self, *args, **kwargs): return 0
        def create_polygon(self, *args, **kwargs): return 0
        def create_line(self, *args, **kwargs): return 0
    random.seed(seed)
    robot = crawler.CrawlingRobot(NullCanvas())
    env = crawler.CrawlingRobotEnvironment(robot)
    agent = QLearningAgent(actionFn=env.getPossibleActions, epsilon=.1, alpha=.5, gamma=.9,
                           numTraining=1)
    trace = []
    for step in range(10000):
        state = env.getCurrentState()
        action = agent.getAction(state)
        successor, reward = env.doAction(action)
        agent.update(state, action, successor, reward)
        trace.append({'step': step+1, 'position': robot.getRobotPosition()[0], 'reward': reward})
    agent.epsilon = agent.alpha = 0
    test_start = robot.getRobotPosition()[0]
    poses = []
    for step in range(300):
        state = env.getCurrentState()
        successor, reward = env.doAction(agent.getAction(state))
        poses.append({'step': step, 'x': robot.getRobotPosition()[0],
                      'angles': robot.getAngles(), 'rotation': robot.getRotationAngle(), 'reward': reward})
    mean_speed = (robot.getRobotPosition()[0] - test_start) / len(poses)
    assert mean_speed > 0, 'Crawler failed to learn positive displacement'
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot([t['step'] for t in trace], [t['position'] for t in trace], c='#388faf')
    axes[0].set(xlabel='Training step', ylabel='Robot x position', title='Crawler | Q-learning over 10,000 actions')
    block = 250
    velocity = [statistics.mean(t['reward'] for t in trace[i:i+block]) for i in range(0, len(trace), block)]
    axes[1].plot(range(block, len(trace)+1, block), velocity, c='#35a788')
    axes[1].axhline(mean_speed, c='#c98144', ls='--', label=f'Frozen test policy: {mean_speed:.2f}/step')
    axes[1].set(xlabel='Training step', ylabel='Mean displacement / action', title='Learned forward motion')
    axes[1].legend(fontsize=8)
    save_figure(fig, dest / 'crawler_learning.png')
    dump(dest / 'crawler_trace.json', {'training': trace, 'test_poses': poses, 'test_mean_speed': mean_speed})
    # Draw exact body/limb coordinates using the same formulas as CrawlingRobot.draw.
    from PIL import Image, ImageDraw
    from artifact_graphics import font
    frames = []
    for pose in poses[:120]:
        image = Image.new('RGB', (850, 300), '#f1f5fb')
        draw = ImageDraw.Draw(image)
        draw.text((20, 15), 'Project 3 | Crawler | learned Q policy', fill='#182338', font=font(22))
        draw.text((20, 49), f"Test step {pose['step']} | x={pose['x']:.1f} | mean speed={mean_speed:.2f}/action",
                  fill='#516276', font=font(16))
        draw.rectangle((0, 240, 850, 300), fill='#bbcadb')
        x1, y1 = 80 + (pose['x'] - test_start) % 600, 240
        r = pose['rotation']
        x2, y2 = x1 + 80*math.cos(r), y1 - 80*math.sin(r)
        x3, y3 = x1 - 40*math.sin(r), y1 - 40*math.cos(r)
        x4, y4 = x3 + 80*math.cos(r), y3 - 80*math.sin(r)
        draw.polygon([(x1,y1),(x2,y2),(x4,y4),(x3,y3)], fill='#319980')
        arm, hand = pose['angles']
        xa, ya = x4+60*math.cos(r+arm), y4-60*math.sin(r+arm)
        xh, yh = xa+40*math.cos(r+hand), ya-40*math.sin(r+hand)
        draw.line([(x4,y4),(xa,ya)], fill='#cf8a36', width=7)
        draw.line([(xa,ya),(xh,yh)], fill='#cf4f57', width=5)
        frames.append(image)
    frames[0].save(dest / 'crawler.gif', save_all=True, append_images=frames[1:], duration=90, loop=0)
    frames[len(frames)//2].save(dest / 'crawler_pose.png')
    return {'training_steps': len(trace), 'test_steps': len(poses), 'test_mean_displacement': mean_speed}


def run_demo(number, dest, seed):
    random.seed(seed)
    if number == '1':
        return search_demo(dest, seed)
    if number == '2':
        return multiagent_demo(dest, seed)
    return {'seed': seed, 'gridworld': gridworld_demo(dest, seed),
            'pacman': learning_pacman_demo(dest, seed), 'crawler': crawler_demo(dest, seed)}
