import torch

from games import TicTacToe, TttGameState
from models import ResNet
from utils import TttStateAgent, RandomAgent


def play_game(p1, p2, wait=False):
    """returns winner: 1 = p1, -1 = p2, None = draw"""
    agents = [p1, p2]
    aidx = 0

    g = TttGameState.new_game()
    while not g.is_over():
        a = agents[aidx].get_action(g)
        g.move(a)
        aidx = 1 - aidx
        if wait:
            print(g.tostr('\n'))
            print()
            asdf = input("press a key")

    return g, g.winner()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

game = TicTacToe()
model = ResNet(game, 4, 128, device)
model.load_state_dict(torch.load(f'Models/{game}Bak/model_1.pt', map_location=device))
model.eval()

my_agent = TttStateAgent(model)
rng = RandomAgent()
b, w = play_game(my_agent, rng, wait=True)
print('X' if w == 1 else 'O' if w == -1 else 'draw')