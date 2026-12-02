"""Level kwargs for `ProcgenGym3Env` that respect procgen's `exploration` mode.

`distribution_mode="exploration"` is not a distribution of levels: procgen pins ONE
fixed hard level per game (`EXPLORATION_LEVEL_SEEDS`: coinrun, caveflyer, leaper,
jumper, maze, heist, climber, ninja) and asserts if the caller also passes
`num_levels` or `start_level`. Every other mode takes `num_levels` as before.
`memory` is an ordinary distribution mode (caveflyer, dodgeball, heist, jumper,
maze, miner; any other game aborts the process in game.cpp) and needs no special case.

In exploration mode there are no unseen levels: "unseen" and "train" evaluation are
the same level, and the report must say so (README 15.8).
"""

MODES = ("easy", "hard", "extreme", "memory", "exploration")
MEMORY_GAMES = ("caveflyer", "dodgeball", "heist", "jumper", "maze", "miner")
EXPLORATION_GAMES = ("coinrun", "caveflyer", "leaper", "jumper", "maze", "heist",
                     "climber", "ninja")


def level_kwargs(distribution, num_levels):
    if distribution == "exploration":
        return {}
    return {"num_levels": num_levels}


def check_game(game, distribution):
    """Fail with a message instead of procgen's process abort."""
    if distribution == "memory" and game not in MEMORY_GAMES:
        raise ValueError(f"{game} has no memory mode (supported: {MEMORY_GAMES})")
    if distribution == "exploration" and game not in EXPLORATION_GAMES:
        raise ValueError(f"{game} has no exploration mode (supported: {EXPLORATION_GAMES})")
