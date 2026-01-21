import torch

from games import TicTacToe
from models import ResNet
from utils import KaggleAgent, evaluateKaggle

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

game = TicTacToe()
model = ResNet(game, 4, 128, device)
model.load_state_dict(torch.load(f'Models/{game}Bak/model_1.pt', map_location=device))
model.eval()
player = KaggleAgent(model, game, args={
    'search': True,
    'augment': False,
    'temperature': 1,
    'num_simulation_games': 100,
    'c_puct': 1,
    'dirichlet_alpha': 0.3,
    'dirichlet_epsilon': 0.0,
})

evaluateKaggle("tictactoe", ["reaction", player.run], num_iterations=100)
