import numpy as np

from games import TttGameState


class PerfectAgent:
    def get_action(self, state: TttGameState):
        return find_best_move(state, state.current_player)


def player_won(env: TttGameState, player: int):
    return env.winner() == player


def find_best_move(state: TttGameState, player: int):
    # make or block a winning move
    for pos in state.legal_actions():
        for player in [-1, 1]:
            tempstate = state.raw_state.copy().reshape(9)
            tempstate[pos] = player
            tempboard = TttGameState(tempstate.reshape((3,3)))
            winner = tempboard.winner()
            if winner is not None:
                return pos

    num_empty = 9 - np.count_nonzero(state.raw_state)
    if player == -1 and num_empty == 6:
        x = 1
        # block winning setup for x:
        # 1. x goes corner
        # 2. o goes middle
        # 3. x goes opposite corner
        # 4. o needs to take a side instead of corner to prevent x win
        if (state.cell(0) == x and state.cell(8) == x) or (
                state.cell(2) == x and state.cell(6) == x
        ):
            for a in state.legal_actions():
                if a in [1, 3, 5, 7]:
                    return a
        # block another winning setup for x:
        # 1. x goes corner
        # 2. o goes middle
        # 3. x goes opposite side
        # 4. o needs to take corner 'between' the 2 xs to prevent x win
        if state.cell(0) == x:
            if state.cell(5) == x:
                return 2
            if state.cell(7) == x:
                return 6
        if state.cell(2) == x:
            if state.cell(3) == x:
                return 0
            if state.cell(7) == x:
                return 8
        if state.cell(6) == x:
            if state.cell(1) == x:
                return 0
            if state.cell(5) == x:
                return 8
        if state.cell(8) == x:
            if state.cell(1) == x:
                return 2
            if state.cell(3) == x:
                return 6
        # block yet another winning setup for x:
        # 1. x goes side
        # 2. o goes middle
        # 3. x goes adjacent side
        # 4. o should take any corner except the one opposite the corner between
        #    the two x's
        if state.cell(1) == x:
            if state.cell(3) == x:
                return 0
            if state.cell(5) == x:
                return 2
        if state.cell(3) == x:
            if state.cell(1) == x:
                return 0
            if state.cell(7) == x:
                return 6
        if state.cell(5) == x:
            if state.cell(1) == x:
                return 2
            if state.cell(7) == x:
                return 8
        if state.cell(7) == x:
            if state.cell(5) == x:
                return 8
            if state.cell(3) == x:
                return 6

    # Prioritize center
    if 4 in list(state.legal_actions()):
        return 4

    # Take a corner
    for a in list(state.legal_actions()):
        if a in [0, 2, 6, 8]:
            return a

    # Take a side
    for a in list(state.legal_actions()):
        if a in [1, 3, 5, 7]:
            return a

    raise Exception("Can't find a move to play!")
