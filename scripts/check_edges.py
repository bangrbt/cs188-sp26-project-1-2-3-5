"""Additional invariants on generic graphs, heuristics and terminal MDP states."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def search_checks():
    import search
    import searchAgents
    from project_demos import initial_state
    class Graph(search.SearchProblem):
        def __init__(self, edges, goal='G'):
            self.edges, self.goal = edges, goal
        def getStartState(self): return 'S'
        def isGoalState(self, state): return state == self.goal
        def getSuccessors(self, state): return self.edges.get(state, [])

    class SearchChecks(unittest.TestCase):
        def test_start_goal_and_disconnected_cycles(self):
            for fn in (search.dfs, search.bfs, search.ucs, search.astar):
                self.assertEqual(fn(Graph({}, 'S')), [])
                self.assertEqual(fn(Graph({'S': [('A','a',1)], 'A': [('S','s',1)]})), [])

        def test_astar_reopens_with_inconsistent_admissible_heuristic(self):
            graph = Graph({'S': [('A','a',3), ('B','b',1)],
                           'A': [('G','g',3)], 'B': [('A','a',1)]})
            self.assertEqual(search.astar(graph, lambda s, p: {'B': 4}.get(s, 0)), ['b','a','g'])
            self.assertEqual(search.ucs(graph), ['b','a','g'])

        def test_heuristic_consistency_on_entire_small_state_spaces(self):
            from collections import deque
            for cls, heuristic, board in [(searchAgents.CornersProblem, searchAgents.cornersHeuristic, 'tinyCorners'),
                                           (searchAgents.FoodSearchProblem, searchAgents.foodHeuristic, 'tinySearch')]:
                problem = cls(initial_state(board))
                queue = deque([problem.getStartState()])
                seen = {problem.getStartState()}
                while queue:
                    state = queue.popleft()
                    h = heuristic(state, problem)
                    self.assertGreaterEqual(h, 0)
                    if problem.isGoalState(state):
                        self.assertEqual(h, 0)
                    for successor, action, cost in problem.getSuccessors(state):
                        self.assertLessEqual(h, cost + heuristic(successor, problem))
                        if successor not in seen:
                            seen.add(successor)
                            queue.append(successor)
                print(f'{board}: consistency verified on {len(seen)} reachable states')
    return SearchChecks


def multiagent_checks():
    import multiAgents
    class State:
        def __init__(self, path=(), count=1): self.path, self.count = path, count
        def getNumAgents(self): return self.count
        def getLegalActions(self, agent=0): return ['low', 'high'] if len(self.path)<self.count else []
        def generateSuccessor(self, agent, action): return State(self.path+(action,), self.count)
        def isWin(self): return False
        def isLose(self): return False
        def getScore(self):
            return (10 if self.path and self.path[0]=='high' else 0)-sum(a=='high' for a in self.path[1:])
    class MultiagentChecks(unittest.TestCase):
        def test_one_agent_and_multiple_ghosts(self):
            for cls in (multiAgents.MinimaxAgent, multiAgents.AlphaBetaAgent, multiAgents.ExpectimaxAgent):
                for count in (1, 2, 4):
                    self.assertEqual(cls(depth='1').getAction(State(count=count)), 'high')

        def test_no_legal_root_actions(self):
            from game import Directions
            for cls in (multiAgents.MinimaxAgent, multiAgents.AlphaBetaAgent, multiAgents.ExpectimaxAgent):
                self.assertEqual(cls(depth='1').getAction(State(('low',))), Directions.STOP)
    return MultiagentChecks


def reinforcement_checks():
    from qlearningAgents import QLearningAgent, ApproximateQAgent
    from valueIterationAgents import ValueIterationAgent, PrioritizedSweepingValueIterationAgent
    class MDP:
        def getStates(self): return ['start', 'dead', 'terminal']
        def getPossibleActions(self, s): return ['go'] if s=='start' else []
        def isTerminal(self, s): return s=='terminal'
        def getTransitionStatesAndProbs(self, s, a): return [('terminal', 1.0)]
        def getReward(self, s, a, ns): return 2
    class ReinforcementChecks(unittest.TestCase):
        def test_terminal_and_actionless_nonterminal(self):
            for cls in (ValueIterationAgent, PrioritizedSweepingValueIterationAgent):
                agent = cls(MDP(), iterations=10)
                self.assertEqual(agent.getValue('start'), 2)
                for state in ('dead', 'terminal'):
                    self.assertEqual(agent.getValue(state), 0)
                    self.assertIsNone(agent.getPolicy(state))
            agent = QLearningAgent(actionFn=lambda s: [])
            self.assertEqual(agent.getValue('terminal'), 0)
            self.assertIsNone(agent.getAction('terminal'))

        def test_unseen_action_beats_negative_seen_action(self):
            agent = QLearningAgent(actionFn=lambda s: ['seen','unseen'], epsilon=0)
            agent.qvalues['s','seen'] = -5
            self.assertEqual(agent.getAction('s'), 'unseen')

        def test_identity_features_equal_tabular_updates(self):
            kwargs = dict(actionFn=lambda s: [] if s=='terminal' else ['a','b'], alpha=.4, gamma=.9)
            tabular, approx = QLearningAgent(**kwargs), ApproximateQAgent(**kwargs)
            for _ in range(5):
                for s,a,ns,r in [('x','a','y',2), ('y','b','terminal',-3), ('y','a','x',1)]:
                    tabular.update(s,a,ns,r)
                    approx.update(s,a,ns,r)
                    self.assertAlmostEqual(tabular.getQValue(s,a), approx.getQValue(s,a))
    return ReinforcementChecks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', choices=['1','2','3'])
    args = parser.parse_args()
    out = ROOT / 'results' / 'projects_1_2_3'
    if not args.project:
        for number in ('1','2','3'):
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--project', number],
                                    capture_output=True, encoding='utf-8', errors='replace')
            dest = out / f'project{number}'
            dest.mkdir(parents=True, exist_ok=True)
            transcript = result.stdout + result.stderr
            (dest / 'edge_checks.log').write_text(transcript, encoding='utf-8')
            print(transcript, end='')
            if result.returncode:
                raise SystemExit(result.returncode)
        return
    name = {'1':'search', '2':'multiagent', '3':'reinforcement'}[args.project]
    sys.path.insert(0, str(ROOT / name))
    os.chdir(ROOT / name)
    cls = {'1': search_checks, '2': multiagent_checks, '3': reinforcement_checks}[args.project]()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
