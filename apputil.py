import numpy as np
from IPython.display import clear_output
import time
import seaborn as sns
import matplotlib.pyplot as plt


def update_board(current_board):
    '''
    Update the game board using the first rule of Conway's Game of Life:
    Any live cell with two or three live neighbours survives.
    
    Parameters
    ----------
    current_board : numpy.ndarray
        A binary array representing the current state of the game board. 
        1 represents a "living" cell and 0 represents a "dead" cell.
        
    Returns
    -------
    numpy.ndarray
        A binary array representing the updated state of the game board
        after applying the survival rule.
    '''
    
    board = np.asarray(current_board, dtype=int)
    if board.ndim != 2:
        raise ValueError("current_board must be a 2D array")

    # sum of the all neighboring cells
    neighbors = (
        np.roll(np.roll(board, 1, axis=0), 1, axis=1)
        + np.roll(np.roll(board, 1, axis=0), 0, axis=1)
        + np.roll(np.roll(board, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(board, 0, axis=0), 1, axis=1)
        + np.roll(np.roll(board, 0, axis=0), -1, axis=1)
        + np.roll(np.roll(board, -1, axis=0), 1, axis=1)
        + np.roll(np.roll(board, -1, axis=0), 0, axis=1)
        + np.roll(np.roll(board, -1, axis=0), -1, axis=1)
    )

    live = board == 1
    stay_alive = live & ((neighbors == 2) | (neighbors == 3))

    return stay_alive.astype(int)


def show_game(game_board, n_steps=10, pause=0.5):
    """
    Show `n_steps` of Conway's Game of Life, given the `update_board` function.

    Parameters
    ----------
    game_board : numpy.ndarray
        A binary array representing the initial starting conditions for Conway's Game of Life. In this array, ` represents a "living" cell and 0 represents a "dead" cell.
    n_steps : int, optional
        Number of game steps to run through, by default 10
    pause : float, optional
        Number of seconds to wait between steps, by default 0.5
    """
    for step in range(n_steps):
        clear_output(wait=True)

        # update board
        game_board = update_board(game_board)

        # show board
        sns.heatmap(game_board, cmap='plasma', cbar=False, square=True)
        plt.title(f'Board State at Step {step + 1}')
        plt.show()

        # wait for the next step
        if step + 1 < n_steps:
            time.sleep(pause)