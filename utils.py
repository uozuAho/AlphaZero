import random

from games import TttGameState, TicTacToe, ConnectFour, C4GameState
from mcts import MCTS
import numpy as np
from kaggle_environments import make, evaluate
import torch

class KaggleAgent:
    def __init__(self, model, game, args):
        self.model = model
        self.game = game
        self.args = args
        if self.args['search']:
            self.mcts = MCTS(model, game, args)

    def run(self, obs, conf):
        player = obs['mark'] if obs['mark'] == 1 else -1
        state = np.array(obs['board']).reshape(self.game.row_count, self.game.column_count)
        state[state==2] = -1
        
        state = self.game.change_perspective(state, player)        

        if self.args['search']:
            policy = self.mcts.search(state)

        else:
            policy, _ = self.model(
                torch.tensor(self.game.get_encoded_state(state), device=self.model.device).unsqueeze(0)
            )

        valid_moves = self.game.get_valid_moves(state)
        policy *= valid_moves
        policy /= np.sum(policy)

        if self.args['temperature'] == 0:
            action = int(np.argmax(policy))
        elif self.args['temperature'] == float('inf'):
            action = np.random.choice([r for r in range(self.game.action_size) if policy[r] > 0])
        else:
            policy = policy ** (1 / self.args['temperature'])
            policy /= np.sum(policy)
            action = np.random.choice(self.game.action_size, p=policy)

        return action

def evaluateKaggle(gameName, players, num_iterations=1):
    if num_iterations == 1:
        env = make(gameName, debug=True)
        env.run(players)
        return env.render(mode="ipython")

    results = np.array(evaluate(gameName, players, num_episodes=num_iterations))[:, 0]
    print(f"""
Player 1 | Wins: {np.sum(results == 1)} | Draws: {np.sum(results == 0)} | Losses: {np.sum(results == -1)}
Player 2 | Wins: {np.sum(results == -1)} | Draws: {np.sum(results == 0)} | Losses: {np.sum(results == 1)}
    """)


class RandomAgent:
    def get_action(self, game: TttGameState):
        return random.choice(list(game.legal_actions()))

class FirstLegalAgent:
    def get_action(self, game: TttGameState):
        return list(game.legal_actions())[0]

class TttStateAgent:
    """Kaggle is weird. This agent deals with TttGameStates"""
    def __init__(self, model, user_args=None):
        self.model = model
        args  = {
                'search': True,
                'augment': False,
                'temperature': 1,
                'num_mcts_searches': 10,
                'C': 1,
                'dirichlet_alpha': 0.3,
                'dirichlet_epsilon': 0.0,
            }
        if user_args:
            args.update(user_args)
        self.args = args
        self.mcts = MCTS(model, TicTacToe(), args)

    def get_action(self, game: TttGameState):
        state = game.raw_state if game.current_player == 1 else TicTacToe().change_perspective(game.raw_state, -1)

        policy = self.mcts.search(state)

        valid_moves = game.legal_action_mask()
        policy *= valid_moves
        policy /= np.sum(policy)

        if self.args['temperature'] == 0:
            action = int(np.argmax(policy))
        elif self.args['temperature'] == float('inf'):
            action = np.random.choice([r for r in range(9) if policy[r] > 0])
        else:
            policy = policy ** (1 / self.args['temperature'])
            policy /= np.sum(policy)
            action = np.random.choice(9, p=policy)

        return action

class C4StateAgent:
    """Kaggle is weird. This agent deals with TttGameStates"""
    def __init__(self, model, user_args=None):
        self.model = model
        self.c4 = ConnectFour()
        args  = {
                'search': True,
                'augment': False,
                'temperature': 1,
                'num_mcts_searches': 10,
                'C': 1,
                'dirichlet_alpha': 0.3,
                'dirichlet_epsilon': 0.0,
            }
        if user_args:
            args.update(user_args)
        self.args = args
        self.mcts = MCTS(model, self.c4, args)

    def get_action(self, game: C4GameState):
        state = game.raw_state if game.current_player == 1 else self.c4.change_perspective(game.raw_state, -1)

        policy = self.mcts.search(state)

        valid_moves = game.legal_action_mask()
        policy *= valid_moves
        policy /= np.sum(policy)

        if self.args['temperature'] == 0:
            action = int(np.argmax(policy))
        elif self.args['temperature'] == float('inf'):
            action = np.random.choice([r for r in range(self.c4.action_size) if policy[r] > 0])
        else:
            policy = policy ** (1 / self.args['temperature'])
            policy /= np.sum(policy)
            action = np.random.choice(self.c4.action_size, p=policy)

        return action

def play_game(p1, p2, wait=False, game="ttt"):
    """returns winner: 1 = p1, -1 = p2, None = draw"""
    agents = [p1, p2]
    aidx = 0

    g = TttGameState.new_game() if game == "ttt" else C4GameState.new_game()
    moves = []
    while not g.is_over():
        a = agents[aidx].get_action(g)
        moves.append(a)
        g.move(a)
        aidx = 1 - aidx
        if wait:
            print(g.tostr('\n'))
            print()
            input("press a key")

    return g, g.winner(), moves


def play_games(p1, p2, n, game="ttt"):
    """returns WLD from p1 perspective"""
    win = 0
    loss = 0
    draw = 0
    for _ in range(n):
        g, w, moves = play_game(p1, p2, game=game)
        if w == 1:
            win += 1
        elif w == -1:
            loss += 1
        else:
            draw += 1
    return win, loss, draw