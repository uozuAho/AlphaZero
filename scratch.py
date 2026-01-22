import torch

from games import TicTacToe
from models import ResNet
from utils import TttStateAgent, RandomAgent, play_games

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