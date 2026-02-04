init:
	uv sync

traint:
	uv run main.py train --game TicTacToe --quick

trainc:
	uv run main.py train --game ConnectFour

evalt:
	uv run main.py eval --game TicTacToe

evalc:
	uv run main.py eval --game ConnectFour

test:
	uv run pytest