init:
	uv sync

train:
	uv run main.py train --game TicTacToe --quick

eval:
	uv run main.py eval

test:
	uv run pytest