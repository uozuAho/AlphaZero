My fork of https://github.com/foersterrobert/AlphaZero. I've added some
usability improvements and experiments.

Flexible and intuitive build of [AlphaZero](https://www.deepmind.com/blog/alphazero-shedding-new-light-on-chess-shogi-and-go).

Currently works out of the box for both ConnectFour and TicTacToe.

# quick start
Requires uv

```sh
make init    # install deps
make test    # run tests
# See makefile for more
```

Alternatively you can also use the pretrained models in the [Models](https://github.com/foersterrobert/AlphaZero/tree/master/Models) folder and test them in [test.ipynb](https://github.com/foersterrobert/AlphaZero/blob/master/test.ipynb)
(set num_iterations to 1 to visualize the board).

![tictactoe](https://raw.githubusercontent.com/foersterrobert/AlphaZero/master/assets/tictactoe.gif)
![connectfour](https://raw.githubusercontent.com/foersterrobert/AlphaZero/master/assets/connectfour.gif)
