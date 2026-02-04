import itertools
import os
import time

import torch
import typer
from torch.optim import Adam
import random
import numpy as np

import perfect_agent
from games import ConnectFour, TicTacToe
from models import ResNet
from utils import KaggleAgent, evaluateKaggle, TttStateAgent, RandomAgent, play_games, C4StateAgent, FirstLegalAgent

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

app = typer.Typer()

@app.command()
def train(game='TicTacToe', quick: bool=False):
    if game == 'TicTacToe':
        train_tictactoe(quick=quick)
    elif game == 'ConnectFour':
        train_connect_four()
    else:
        print(f'unknown game: {game}')

@app.command()
def eval(game='TicTacToe'):
    if game == 'TicTacToe':
        eval_ttt()
    elif game == 'ConnectFour':
        eval_c4()
    else:
        print(f'unknown game: {game}')

def eval_ttt():
    game = TicTacToe()
    model = ResNet(game, 4, 64, device)
    model.load_state_dict(torch.load(f'Models/{game}/model.pt', map_location=device))
    model.eval()
    az_agent = TttStateAgent(model, {
        "num_mcts_searches": 10,
    })
    rng = RandomAgent()
    perf = perfect_agent.PerfectAgent()

    w, l, d = play_games(az_agent, rng, 100)
    print("as X vs rng, WLD: ", w, l, d)
    l, w, d = play_games(rng, az_agent, 100)
    print("as O vs rng, WLD: ", w, l, d)
    w, l, d = play_games(az_agent, perf, 100)
    print("as X vs perfect, WLD: ", w, l, d)
    l, w, d = play_games(perf, az_agent, 100)
    print("as O vs perfect, WLD: ", w, l, d)

def eval_c4():
    game = ConnectFour()
    model = ResNet(game, 9, 128, device)
    model.load_state_dict(torch.load(f'Models/{game}/model.pt', map_location=device))
    model.eval()
    az_agent = C4StateAgent(model, {
        "num_mcts_searches": 10,
    })
    rng = RandomAgent()
    fl = FirstLegalAgent()
    w, l, d = play_games(az_agent, rng, 50, game="c4")
    print("az X vs rng, WLD: ", w, l, d)
    l, w, d = play_games(rng, az_agent, 50, game="c4")
    print("az O vs rng, WLD: ", w, l, d)
    w, l, d = play_games(az_agent, fl, 50, game="c4")
    print("az X vs first legal, WLD: ", w, l, d)
    l, w, d = play_games(fl, az_agent, 50, game="c4")
    print("az O vs first legal, WLD: ", w, l, d)


def learn(args, game, model, optimizer):
    load = False
    parallel = True

    os.makedirs(f'Models/{game}', exist_ok=True)
    if load:
        model.load_state_dict(torch.load(f'Models/{game}/model.pt', map_location=device))
        optimizer.load_state_dict(torch.load(f'Models/{game}/optimizer.pt', map_location=device))

    if parallel:
        from alphaZeroParallel import AlphaZeroParallel as AlphaZero
    else:
        from alphaZero import AlphaZero

    alphaZero = AlphaZero(model, optimizer, game, args)
    alphaZero.learn()

def train_tictactoe(quick=False):
    train_args = {
        'num_iterations': 1 if quick else 2,              # number of highest level iterations
        'num_selfPlay_iterations': 50 if quick else 200,   # number of self-play games to play within each iteration
        'num_parallel_games': 50 if quick else 200,        # number of games to play in parallel
        'num_mcts_searches': 10 if quick else 60,          # number of mcts simulations when selecting a move within self-play
        'num_epochs': 1 if quick else 4,                  # number of epochs for training on self-play data for each iteration
        'batch_size': 64,                 # batch size for training
        'temperature': 1.25,                 # temperature for the softmax selection of moves
        'C': 2,                      # the value of the constant policy
        'augment': False,                 # whether to augment the training data with flipped states
        'dirichlet_alpha': 0.3,           # the value of the dirichlet noise
        'dirichlet_epsilon': 0.125,       # the value of the dirichlet noise
    }

    game = TicTacToe()
    model = ResNet(game, 4, 64, device)
    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    az_agent = TttStateAgent(model, {"num_mcts_searches": 10})
    rng = RandomAgent()
    pf = perfect_agent.PerfectAgent()

    for i in itertools.count():
        start = time.perf_counter()
        learn(train_args, game, model, optimizer)
        games_played = (i + 1) * train_args['num_iterations'] * train_args['num_selfPlay_iterations']
        dur = time.perf_counter() - start
        print(f"{games_played} games trained. {games_played/dur:.2f} games/sec")
        w, l, d = play_games(az_agent, rng, 20)
        print("as X vs rng, WLD: ", w, l, d)
        w, l, d = play_games(rng, az_agent, 20)
        print("as O vs rng, WLD: ", l, w, d)
        w, l, d = play_games(az_agent, pf, 20)
        print("as X vs perfect, WLD: ", w, l, d)
        w, l, d = play_games(pf, az_agent, 20)
        print("as O vs perfect, WLD: ", l, w, d)

def train_connect_four():
    args = {
        'num_iterations': 1,             # number of highest level iterations
        'num_selfPlay_iterations': 100,   # number of self-play games to play within each iteration
        'num_parallel_games': 20,        # number of games to play in parallel
        'num_mcts_searches': 60,         # number of mcts simulations when selecting a move within self-play
        'num_epochs': 4,                  # number of epochs for training on self-play data for each iteration
        'batch_size': 128,                # batch size for training
        'temperature': 1.25,                 # temperature for the softmax selection of moves
        'C': 2,                      # the value of the constant policy
        'augment': False,                 # whether to augment the training data with flipped states
        'dirichlet_alpha': 0.3,           # the value of the dirichlet noise
        'dirichlet_epsilon': 0.25,        # the value of the dirichlet noise
    }

    game = ConnectFour()
    model = ResNet(game, 9, 128, device)
    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    az_agent = C4StateAgent(model, {
        'num_mcts_searches': 10,
    })
    rng = RandomAgent()
    fl = FirstLegalAgent()

    for i in itertools.count():
        print(f"trained {i * args['num_selfPlay_iterations']} games")
        w, l, d = play_games(az_agent, rng, 20, game="c4")
        print("as X vs rng, WLD: ", w, l, d)
        l, w, d = play_games(rng, az_agent, 20, game="c4")
        print("as O vs rng, WLD: ", w, l, d)
        w, l, d = play_games(az_agent, fl, 20, game="c4")
        print("as X vs first legal, WLD: ", w, l, d)
        l, w, d = play_games(fl, az_agent, 20, game="c4")
        print("as O vs first legal, WLD: ", w, l, d)
        learn(args, game, model, optimizer)


if __name__ == '__main__':
    app()
