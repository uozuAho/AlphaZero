from pathlib import Path

import torch

import perfect_agent
from games import TicTacToe, TttGameState
from models import ResNet
from utils import TttStateAgent, RandomAgent, play_games


ROOT_DIR = Path(__file__).parent
MODELS_DIR = ROOT_DIR/"Models/TicTacToe"


def test_mine_vs_random():
    device = 'cpu'
    game = TicTacToe()
    model = ResNet(game, 4, 64, device)
    model.load_state_dict(torch.load(MODELS_DIR/"model.pt", map_location=device))

    my_agent = TttStateAgent(model)
    rng = RandomAgent()
    agents = [my_agent, rng]
    aidx = 0

    g = TttGameState.new_game()
    while not g.is_over():
        a = agents[aidx].get_action(g)
        g.move(a)
        aidx = 1 - aidx


def test_perfect_never_loses_to_random():
    p = perfect_agent.PerfectAgent()
    rng = RandomAgent()
    w,l,d = play_games(p, rng, 100)
    assert l == 0

def test_perfect_x_should_block_win():
    p = perfect_agent.PerfectAgent()
    env = TttGameState.from_str("..x|.oo|..x")
    action = p.get_action(env)
    assert action == 3


def test_perfect_o_should_block_win():
    p = perfect_agent.PerfectAgent()
    env = TttGameState.from_str("x.o|.xx|..o")
    action = p.get_action(env)
    assert action == 3
