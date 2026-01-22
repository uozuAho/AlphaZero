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


def play_games(p1, p2, n):
    win = 0
    loss = 0
    draw = 0
    for _ in range(n):
        _, w = play_game(p1, p2)
        if w == 1:
            win += 1
        elif w == -1:
            loss += 1
        else:
            draw += 1
    return win, loss, draw


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

game = TicTacToe()
model = ResNet(game, 4, 128, device)
model.load_state_dict(torch.load(f'Models/{game}Bak/model_1.pt', map_location=device))
model.eval()

my_agent = TttStateAgent(model, {"num_mcts_searches": 1})
rng = RandomAgent()

# while True:
#     b, w = play_game(rng, my_agent, wait=True)
#     print('X' if w == 1 else 'O' if w == -1 else 'draw')

w,l,d = play_games(my_agent, rng, 100)
print("as X, WLD: ", w, l, d)
# l,w,d = play_games(rng, my_agent, 1000)
# print("as O, WLD: ", w, l, d)