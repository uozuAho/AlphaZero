init:
	uv sync

train:
	uv run main.py train --game TicTacToe --quick

train-long:
	uv run main.py train --game TicTacToe

evalt:
	uv run main.py eval --game TicTacToe

evalc:
	uv run main.py eval --game ConnectFour

test:
	uv run pytest