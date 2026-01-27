init:
	uv sync

train:
	uv run main.py train --game TicTacToe --quick

train-long:
	uv run main.py train --game TicTacToe

eval:
	uv run main.py eval

test:
	uv run pytest