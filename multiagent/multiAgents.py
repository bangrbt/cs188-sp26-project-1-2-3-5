# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        if successorGameState.isWin():
            return float('inf')
        if successorGameState.isLose():
            return -float('inf')
        foods = newFood.asList()
        score = successorGameState.getScore() - 5 * len(foods)
        score += 16 * (currentGameState.getNumFood() - len(foods))
        if foods:
            score += 12.0 / (1 + min(manhattanDistance(newPos, f) for f in foods))
        capsules = successorGameState.getCapsules()
        score += 30 * (len(currentGameState.getCapsules()) - len(capsules))
        score -= 12 * len(capsules)
        if action == Directions.STOP:
            score -= 10
        for ghost in newGhostStates:
            distance = manhattanDistance(newPos, ghost.getPosition())
            if ghost.scaredTimer > distance:
                score += 18.0 / (distance + 1)
            elif ghost.scaredTimer == 0:
                if distance <= 1:
                    score -= 150
                elif distance == 2:
                    score -= 25
                else:
                    score -= 3.0 / distance
        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        count = gameState.getNumAgents()

        def value(state, agent, depth):
            if state.isWin() or state.isLose() or depth >= self.depth:
                return self.evaluationFunction(state)
            actions = state.getLegalActions(agent)
            if not actions:
                return self.evaluationFunction(state)
            nextAgent = (agent + 1) % count
            nextDepth = depth + (nextAgent == 0)
            scores = (value(state.generateSuccessor(agent, action), nextAgent, nextDepth)
                      for action in actions)
            return max(scores) if agent == 0 else min(scores)

        actions = gameState.getLegalActions(0)
        if not actions or gameState.isWin() or gameState.isLose():
            return Directions.STOP
        nextAgent = 1 % count
        bestScore, bestAction = -float('inf'), actions[0]
        for action in actions:
            score = value(gameState.generateSuccessor(0, action), nextAgent, int(nextAgent == 0))
            if score > bestScore:
                bestScore, bestAction = score, action
        return bestAction

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        count = gameState.getNumAgents()

        def value(state, agent, depth, alpha, beta):
            if state.isWin() or state.isLose() or depth >= self.depth:
                return self.evaluationFunction(state)
            actions = state.getLegalActions(agent)
            if not actions:
                return self.evaluationFunction(state)
            nextAgent = (agent + 1) % count
            nextDepth = depth + (nextAgent == 0)
            best = -float('inf') if agent == 0 else float('inf')
            for action in actions:
                score = value(state.generateSuccessor(agent, action), nextAgent,
                              nextDepth, alpha, beta)
                if agent == 0:
                    best = max(best, score)
                    # Strict comparisons preserve the expansion order required by CS188.
                    if best > beta:
                        return best
                    alpha = max(alpha, best)
                else:
                    best = min(best, score)
                    if best < alpha:
                        return best
                    beta = min(beta, best)
            return best

        actions = gameState.getLegalActions(0)
        if not actions or gameState.isWin() or gameState.isLose():
            return Directions.STOP
        nextAgent = 1 % count
        alpha, beta = -float('inf'), float('inf')
        bestScore, bestAction = -float('inf'), actions[0]
        for action in actions:
            score = value(gameState.generateSuccessor(0, action), nextAgent,
                          int(nextAgent == 0), alpha, beta)
            if score > bestScore:
                bestScore, bestAction = score, action
            alpha = max(alpha, bestScore)
        return bestAction

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        count = gameState.getNumAgents()

        def value(state, agent, depth):
            if state.isWin() or state.isLose() or depth >= self.depth:
                return self.evaluationFunction(state)
            actions = state.getLegalActions(agent)
            if not actions:
                return self.evaluationFunction(state)
            nextAgent = (agent + 1) % count
            nextDepth = depth + (nextAgent == 0)
            scores = [value(state.generateSuccessor(agent, action), nextAgent, nextDepth)
                      for action in actions]
            return max(scores) if agent == 0 else sum(scores) / len(scores)

        actions = gameState.getLegalActions(0)
        if not actions or gameState.isWin() or gameState.isLose():
            return Directions.STOP
        nextAgent = 1 % count
        bestScore, bestAction = -float('inf'), actions[0]
        for action in actions:
            score = value(gameState.generateSuccessor(0, action), nextAgent, int(nextAgent == 0))
            if score > bestScore:
                bestScore, bestAction = score, action
        return bestAction

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    Reward score, progress towards food and capsules, and reachable scared ghosts.
    Penalize remaining objectives and proximity to active ghosts.
    """
    if currentGameState.isWin():
        return float('inf')
    if currentGameState.isLose():
        return -float('inf')
    pos = currentGameState.getPacmanPosition()
    foods = currentGameState.getFood().asList()
    capsules = currentGameState.getCapsules()
    result = currentGameState.getScore() - 4 * len(foods) - 18 * len(capsules)
    if foods:
        result += 12.0 / (1 + min(manhattanDistance(pos, food) for food in foods))
    if capsules:
        result += 4.0 / (1 + min(manhattanDistance(pos, cap) for cap in capsules))
    for ghost in currentGameState.getGhostStates():
        distance = manhattanDistance(pos, ghost.getPosition())
        if ghost.scaredTimer > distance:
            result += 30.0 / (distance + 1)
        elif ghost.scaredTimer == 0:
            if distance < 2:
                result -= 160
            elif distance < 4:
                result -= 15.0 / distance
    return result

# Abbreviation
better = betterEvaluationFunction
