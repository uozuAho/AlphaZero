from games import TttGameState, C4GameState


def test_ttt_game():
    game = TttGameState.new_game()
    assert game.current_player == 1
    while not game.is_over():
        la = list(game.legal_actions())
        a = la[0]
        game.move(a)
    # should get xox|oxo|x..
    assert game.winner() == 1
    assert game.raw_state.reshape(9).tolist() == [1,-1,1, -1,1,-1, 1,0,0]


def test_c4_game():
    game = C4GameState.new_game()
    assert game.current_player == 1
    while not game.is_over():
        la = list(game.legal_actions())
        a = la[0]
        game.move(a)
    assert game.done
    assert game.winner() == 1