from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent / "runs"


class Hyperparameters():
    def __init__(self, data_dir = "~/vgc_endgames_ma"):
        self.data_dir = data_dir
        self.run_dir = str(RUNS_DIR)
        self.RL_load_path = f'{self.run_dir}/final_weights.pth'
        self.save_path = f'{self.run_dir}/final_weights'
        self.learning_rate = 5e-4
        self.discount_factor = 0.99
        self.batch_size = 64
        self.targetDQN_update_rate = 500      # in environment steps
        self.num_episodes = 20000
        self.num_test_episodes = 500
        self.epsilon_decay = 0.9997           # per episode: 0.99 -> 0.01 after ~15k episodes
        self.buffer_size = 20000

        # project specific 
        self.learning_starts = 1000           # transitions in the buffer before SGD starts
        self.hp_shaping = 0.0                 # 0 = sparse +-1 reward (see EndgameEnv)
        self.double_dqn = False               # True: online net picks the next action, target net evaluates it
        self.per_mon = False                  # True: one Q head per pokemon (2 x 25 outputs) instead of 625 joint actions
        self.qsa = False                      # True: q(s, a) network, the action is an input and only legal actions are scored
        self.max_turns = 30                  # truncate the episode after this many turns
        self.ally_targets = True              # 625 joint actions (False: 289)
        self.test_opponent = None             # e.g. {"name": "sh"}; None = record's original agent
        self.eval_split = "val"               # split loaded when train_mode=False: "val", or "test" for a held-out test folder
        self.max_records = None               # cap on checkpoints loaded (None = all)
        self.checkpoint_every = 1000          # save ckpt_<episode>.pth every N episodes
        self.seed = 0

        # Warm start from behaviour cloning (see src/bc and docs/behaviour_cloning.md)
        self.init_weights = None              # .pth loaded into the online and target DQN (e.g. a BC clone)
        self.epsilon_start = 0.99
        self.demo_dir = None                  # demo shards from src/bc/collect_demos.py, for the margin loss
        self.demo_label_weights = None        # .pth whose greedy action is the demo label (the BC clone)
        self.demo_lambda = 0.0                # weight of the DQfD large-margin loss on the demos (0 = off)
        self.demo_margin = 0.1                # margin l(a_E, a) for a != a_E

    def change(self, **kwargs):
        '''
        Change any hyperparameter by name, e.g.
        hp.change(num_episodes=5000, epsilon_decay=0.999, batch_size=32)
        '''
        for name, value in kwargs.items():
            if not hasattr(self, name):
                raise AttributeError(f"unknown hyperparameter: {name}")
            setattr(self, name, value)
        if "run_dir" in kwargs:
            self.RL_load_path = f'{self.run_dir}/final_weights.pth'
            self.save_path = f'{self.run_dir}/final_weights'
