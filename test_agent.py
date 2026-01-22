import torch

from games import TicTacToe, TttGameState
from models import ResNet
from utils import TttStateAgent, RandomAgent


def test_mine_vs_random():
    device = 'cpu'
    game = TicTacToe()
    model = ResNet(game, 4, 128, device)
    model.load_state_dict(torch.load(f'Models/{game}Bak/model_1.pt', map_location=device))

    my_agent = TttStateAgent(model)
    rng = RandomAgent()
    agents = [my_agent, rng]
    aidx = 0

    g = TttGameState.new_game()
    while not g.is_over():
        a = agents[aidx].get_action(g)
        g.move(a)
        aidx = 1 - aidx