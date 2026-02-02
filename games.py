import numpy as np

class ConnectFour:
    def __init__(self):
        self.row_count = 6
        self.column_count = 7
        self.action_size = self.column_count
        self.in_a_row = 4
        
    def __repr__(self):
        return "ConnectFour"
        
    def get_initial_state(self):
        return np.zeros((self.row_count, self.column_count))
    
    def get_next_state(self, state, action, player):
        row = np.max(np.where(state[:, action] == 0))
        state[row, action] = player
        return state
    
    def get_valid_moves(self, state):
        if len(state.shape) == 3:
            return (state[:, 0] == 0).astype(np.uint8)
        return (state[0] == 0).astype(np.uint8)
    
    def check_win(self, state, action):
        if action == None:
            return False
        
        row = np.min(np.where(state[:, action] != 0))
        column = action
        player = state[row][column]

        def count(offset_row, offset_column):
            for i in range(1, self.in_a_row):
                r = row + offset_row * i
                c = action + offset_column * i
                if (
                    r < 0 
                    or r >= self.row_count
                    or c < 0 
                    or c >= self.column_count
                    or state[r][c] != player
                ):
                    return i - 1
            return self.in_a_row - 1

        return (
            count(1, 0) >= self.in_a_row - 1 # vertical
            or (count(0, 1) + count(0, -1)) >= self.in_a_row - 1 # horizontal
            or (count(1, 1) + count(-1, -1)) >= self.in_a_row - 1 # top left diagonal
            or (count(1, -1) + count(-1, 1)) >= self.in_a_row - 1 # top right diagonal
        )
    
    def get_value_and_terminated(self, state, action):
        if self.check_win(state, action):
            return 1, True
        if np.sum(self.get_valid_moves(state)) == 0:
            return 0, True
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        return state * player
    
    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        
        if len(state.shape) == 3:
            encoded_state = np.swapaxes(encoded_state, 0, 1)
        
        return encoded_state
    
class TicTacToe:
    def __init__(self):
        self.row_count = 3
        self.column_count = 3
        self.action_size = self.row_count * self.column_count
        
    def __repr__(self):
        return "TicTacToe"
        
    def get_initial_state(self):
        return np.zeros((self.row_count, self.column_count))
    
    def get_next_state(self, state, action, player):
        row = action // self.column_count
        column = action % self.column_count
        state[row, column] = player
        return state
    
    def get_valid_moves(self, state):
        if len(state.shape) == 3:
            return (state.reshape(-1, 9) == 0).astype(np.uint8)
        return (state.reshape(9) == 0).astype(np.uint8)
    
    def check_win(self, state, action):
        if action == None:
            return False
        
        row = action // self.column_count
        column = action % self.column_count
        player = state[row, column]
        
        return (
            np.sum(state[row, :]) == player * self.column_count
            or np.sum(state[:, column]) == player * self.row_count
            or np.sum(np.diag(state)) == player * self.row_count
            or np.sum(np.diag(np.flip(state, axis=0))) == player * self.row_count
        )
    
    def get_value_and_terminated(self, state, action):
        if self.check_win(state, action):
            return 1, True
        if np.sum(self.get_valid_moves(state)) == 0:
            return 0, True
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        return state * player
    
    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        
        if len(state.shape) == 3:
            encoded_state = np.swapaxes(encoded_state, 0, 1)
        
        return encoded_state

_ttt = TicTacToe()  # dunno why this is a class

class TttGameState:
    """Wrapper for this dude's game since it makes no sense"""
    def __init__(self, state: np.ndarray):
        self.raw_state = state
        self.current_player = self._calc_current_player()

    @staticmethod
    def new_game():
        return TttGameState(TicTacToe().get_initial_state())

    @staticmethod
    def from_str(s: str):
        arr = [1 if c == 'x' else -1 if c == 'o' else 0
               for c in s.lower().replace('|', '')]
        assert len(arr) == 9
        return TttGameState(np.array(arr).reshape((3,3)))


    def __str__(self):
        b = self.raw_state.reshape(9)
        return ''.join('x' if x == 1 else 'o' if x == -1 else '.' for x in b)

    def cell(self, c: int):
        return self.raw_state.reshape(9)[c]

    def copy(self):
        return TttGameState(self.raw_state.copy())

    def tostr(self, sep=''):
        b = self.raw_state.reshape(9)
        s = ''.join('x' if x == 1 else 'o' if x == -1 else '.' for x in b)
        if not sep:
            return s
        return s[:3] + sep + s[3:6] + sep + s[6:]

    def move(self, action):
        assert self.current_player == self._calc_current_player()
        board = self.raw_state.reshape(9)
        assert not self.is_over()
        assert board[action] == 0
        count1 = np.count_nonzero(self.raw_state == 1)
        count2 = np.count_nonzero(self.raw_state == -1)
        assert abs(count1 - count2) <= 1
        assert  count2 - count1 <= 0  # should never be more Os that Xs
        self.raw_state = _ttt.get_next_state(self.raw_state, action, self.current_player)
        self.current_player *= -1

    def _calc_current_player(self):
        count1 = np.count_nonzero(self.raw_state == 1)
        count2 = np.count_nonzero(self.raw_state == -1)
        if count1 > count2:
            return -1
        return 1

    def is_over(self):
        w = self.winner()
        if w:
            return True
        else:
            return np.count_nonzero(self.raw_state == 0) == 0

    def winner(self):
        winning_combinations = [
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (0, 3, 6),
            (1, 4, 7),
            (2, 5, 8),
            (0, 4, 8),
            (2, 4, 6),
        ]
        board = self.raw_state.reshape(9)
        for a, b, c in winning_combinations:
            if board[a] != 0 and board[a] == board[b] == board[c]:
                return board[a]
        return None

    def legal_actions(self):
        for i,b in enumerate(_ttt.get_valid_moves(self.raw_state)):
            if b:
                yield i

    def legal_action_mask(self):
        return _ttt.get_valid_moves(self.raw_state)

_c4 = ConnectFour()
c4ncells = _c4.row_count * _c4.column_count

class C4GameState:
    """Wrapper for this dude's game since it makes no sense"""
    def __init__(self, state: np.ndarray):
        self.raw_state = state
        self.current_player = self._calc_current_player()
        self.done = False
        self._winner = None

    @staticmethod
    def new_game():
        return C4GameState(_c4.get_initial_state())

    @staticmethod
    def from_str(s: str):
        arr = [1 if c == 'x' else -1 if c == 'o' else 0
               for c in s.lower().replace('|', '')]
        assert len(arr) == _c4.row_count * _c4.column_count
        return C4GameState(np.array(arr).reshape((_c4.row_count,_c4.column_count)))

    def winner(self):
        return self._winner

    def cell(self, c: int):
        return self.raw_state.reshape(c4ncells)[c]

    def copy(self):
        s = C4GameState(self.raw_state.copy())
        s.done = self.done
        s._winner = self._winner
        return s

    def move(self, action):
        assert self.current_player == self._calc_current_player()
        board = self.raw_state.reshape(c4ncells)
        assert not self.is_over()
        assert board[action] == 0
        count1 = np.count_nonzero(self.raw_state == 1)
        count2 = np.count_nonzero(self.raw_state == -1)
        assert abs(count1 - count2) <= 1
        assert count2 - count1 <= 0  # should never be more Os that Xs
        self.raw_state = _c4.get_next_state(self.raw_state, action, self.current_player)
        if _c4.check_win(self.raw_state, action):
            self.done = True
            self._winner = self.current_player
        if not any (_c4.get_valid_moves(self.raw_state)):
            self.done = True
        self.current_player *= -1

    def is_over(self):
        return self.done

    def _calc_current_player(self):
        count1 = np.count_nonzero(self.raw_state == 1)
        count2 = np.count_nonzero(self.raw_state == -1)
        if count1 > count2:
            return -1
        return 1

    def legal_actions(self):
        for i,b in enumerate(_c4.get_valid_moves(self.raw_state)):
            if b:
                yield i

    def legal_action_mask(self):
        return _c4.get_valid_moves(self.raw_state)