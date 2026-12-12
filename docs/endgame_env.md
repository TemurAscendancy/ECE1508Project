# Endgame env

- `src/endgame_env/endgame_env.py`: `EndgameEnv`, a gymnasium env. `reset()` restores a random checkpoint (see [data_extraction.md](data_extraction.md)) with fresh sim randomness. The learner plays one side and the opponent is the agent that originally played the other side.

- No Showdown server is needed. The env starts a `SimBridge` (from `local_sim.py`), which launches `sim_bridge.js` in Node and talks to it over stdin/stdout pipes. Battles run fully locally.

- `src/endgame_env/encoding.py`: called by the env on every `reset()` and `step()`.
    - `encode_obs(battle)` → state vector
    - `legal_actions(battle, spec)` → action mask
    - `decode(action, ...)` → poke-env order sent to the sim

## State, action, reward

- **State (2,170 floats):** vgc-bench's `PolicyPlayer` embedding.
    - 0–27: global (weather, terrain)
    - 28–56: our side conditions (tailwind, screens, ...); 57–85: same for the opponent
    - 86–2169: 4 × 521 per active Pokémon (ours a/b, then theirs a/b): ability, item, moves, stats, types, HP, status, boosts, ...

- **Action (625 discrete):** a joint action for both slots, 25 × 25.
    - Per slot, 25 options: pass, or 4 moves × 3 targets (foe a, foe b, ally) × with/without mega.
    - `info["action_mask"]` marks the legal ones (PP, choice lock, taunt, fainted targets, ...).
    - With `ally_targets=False` it drops to 17 per slot, or 289 joint actions.

- **Reward:** +1 win, −1 loss at the end. Optional `hp_shaping=λ` adds `λ × Δ(own HP − opp HP)` per step. Episodes truncate after 30 turns.

## Example

A random policy playing one endgame (run from `ECE1508Project/`, with `<DATA_DIR>` holding `endgames.jsonl`):

```python
import sys
sys.path.insert(0, "src/endgame_env")
import numpy as np
from endgame_env import EndgameEnv

env = EndgameEnv("<DATA_DIR>", split="train")
obs, info = env.reset(seed=0)

done = False
while not done:
    legal = np.flatnonzero(info["action_mask"])
    action = np.random.choice(legal)  # your policy here
    print(env.describe_action(action))  # e.g. [a: move1->foe b | b: move3->foe a]
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print("won" if info["won"] else "lost", reward)
env.close()
```

- Put `opponent={"name": "sh"}` in the EndgameEnv instantiation to choose the opponent.
- `reset(options={"index": i, "side": "p1"})` picks a specific scenario.

## AI Usage

- Used to help set the correct filepaths at the top of the file.

- Used to help polish the documentation.