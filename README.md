Flexible and intuitive build of [AlphaZero](https://www.deepmind.com/blog/alphazero-shedding-new-light-on-chess-shogi-and-go).

Currently works out of the box for both ConnectFour and TicTacToe.

Use [main.py](https://github.com/foersterrobert/AlphaZero/blob/master/main.py) for training your own models.

```sh
make init
make train
```

Alternatively you can also use the pretrained models in the [Models](https://github.com/foersterrobert/AlphaZero/tree/master/Models) folder and test them in [test.ipynb](https://github.com/foersterrobert/AlphaZero/blob/master/test.ipynb)
(set num_iterations to 1 to visualize the board).

![tictactoe](https://raw.githubusercontent.com/foersterrobert/AlphaZero/master/assets/tictactoe.gif)
![connectfour](https://raw.githubusercontent.com/foersterrobert/AlphaZero/master/assets/connectfour.gif)


# todo
- prin stats during training
    - how many games played
    - size of replay mem
    - epoch is all of replay mem?
    - maybe training loss. compare to my training stats for above first
- why my az not as good as this one?


# how alphazero works
From chatgpt + code investigation

- nn: policy + value heads
  - [resnet](https://github.com/foersterrobert/AlphaZero/blob/c253678a9426d2827a66693c01ba0f514e566458/models.py#L4)
    - start: conv2d -> batchnorm
    - middle: resnet. res block = 2*(conv2d + batchnorm) + input
    - policy head: conv2d -> batchnorm -> linear
    - value head: conv2d -> batchnorm -> linear
    - ospiel resnet seems similar: https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/alpha_zero/model.py
- mcts:
    - each node tracks:
        - S: state (note: azfromscratch inverts state each turn so that player doesn't need to be tracked: https://github.com/foersterrobert/AlphaZero/blob/c253678a9426d2827a66693c01ba0f514e566458/alphaZero.py#L22)
        - P: model policy output
        - N: visit count
        - Q: average value
    - careful: mcts value backpropagation is not nn model backprop
    - chosen action: node with highest visit count
- training: (azfromscratch calls this learn: https://github.com/foersterrobert/AlphaZero/blob/c253678a9426d2827a66693c01ba0f514e566458/alphaZero.py#L70)
    - record: (state, mcts action distribution, final game result)
    - self-play with current network: https://github.com/foersterrobert/AlphaZero/blob/c253678a9426d2827a66693c01ba0f514e566458/alphaZero.py#L16
    - update network (azfromscratch calls this train: https://github.com/foersterrobert/AlphaZero/blob/c253678a9426d2827a66693c01ba0f514e566458/alphaZero.py#L48)
        - make network policy match mcts
        - make network value match final result
        - regularize to prevent overfitting
    - evaluate network against old one - only replace if better
      - note: azfromscratch doesn't do this (ospiel seems not to, either)

For comparison: openspiel az ttt example: https://github.com/google-deepmind/open_spiel/blob/71908ad6d7f95e628792d383c5d3d3875cfe5c75/open_spiel/python/algorithms/tf/tic_tac_toe_alpha_zero_example.py#L15
    - resnet, width 128, depth 2, https://github.com/google-deepmind/open_spiel/blob/71908ad6d7f95e628792d383c5d3d3875cfe5c75/open_spiel/python/algorithms/tf/tic_tac_toe_alpha_zero_example.py#L55
    - actors play games: https://github.com/google-deepmind/open_spiel/blob/71908ad6d7f95e628792d383c5d3d3875cfe5c75/open_spiel/python/algorithms/alpha_zero/alpha_zero.py#L267
        - trajectory: list of (obs, current player, legal actions mask, action, policy, R/explore count)
    - evaluators play against mcts (random rollout): https://github.com/google-deepmind/open_spiel/blob/71908ad6d7f95e628792d383c5d3d3875cfe5c75/open_spiel/python/algorithms/alpha_zero/alpha_zero.py#L285
        - these seem to be just for monitoring: nn update is independent of evaluation outcomes