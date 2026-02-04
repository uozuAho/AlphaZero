init:
	uv sync

# train TTT bot
traint:
	uv run main.py train --game TicTacToe --quick

# train connect four bot
trainc:
	uv run main.py train --game ConnectFour

# TTT evaluate pre-trained bot against a few simple agents
evalt:
	uv run main.py eval --game TicTacToe

# connect four: evaluate pre-trained bot against a few simple agents
evalc:
	uv run main.py eval --game ConnectFour

test:
	uv run pytest