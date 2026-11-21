import numpy as np
import yaml
from tensortrade.env.default.rewards import RewardScheme

class EvoTradeReward(RewardScheme):
    """
    Custom Reward Scheme for EvoTrade.
    Formula: Reward = Differential Sharpe Ratio - (lambda * Drawdown)
    """
    registered_name = "evotrade"

    def __init__(self, config_path='configs/reward.yaml'):
        super().__init__()
        try:
            with open(config_path, 'r') as f:
                self.cfg = yaml.safe_load(f)
        except FileNotFoundError:
            self.cfg = {}

        self.lambda_dd = self.cfg.get('lambda_drawdown', 0.1)
        self.eta = self.cfg.get('ema_eta', 0.01)
        self.clip = self.cfg.get('clip_value', 1.0)
        self.sell_bonus = self.cfg.get('sell_bonus', 0.001)

        # State for Differential Sharpe
        self.A = 0.0 # EMA of returns
        self.B = 0.0 # EMA of squared returns

        # State for Drawdown
        self.peak_net_worth = -np.inf
        self.prev_nw = None
        self.last_action = None # Track action for hold penalty

    def reward(self, env) -> float:
        return self.get_reward(env.action_scheme.portfolio)

    def get_reward(self, portfolio) -> float:
        current_nw = portfolio.net_worth

        # Handle first step
        if self.peak_net_worth == -np.inf:
            self.peak_net_worth = current_nw
            self.prev_nw = current_nw
            return 0.0

        if self.prev_nw is None:
            self.prev_nw = current_nw
            return 0.0

        # 2. Calculate Return
        ret = (current_nw - self.prev_nw) / self.prev_nw
        self.prev_nw = current_nw

        # 3. Differential Sharpe Ratio (Moody & Saffell)
        self.A = (1 - self.eta) * self.A + self.eta * ret
        self.B = (1 - self.eta) * self.B + self.eta * (ret**2)

        variance = max(self.B - self.A**2, 1e-6)
        diff_sharpe = (self.B * ret - self.A * (self.B - self.A**2)) / (variance**1.5)
        diff_sharpe = np.clip(diff_sharpe, -self.clip, self.clip)

        # 4. Drawdown Penalty
        if current_nw > self.peak_net_worth:
            # New Peak Bonus: reward agent for breaking previous records
            # This encourages "winning" behavior over "safe" behavior
            bonus = (current_nw - self.peak_net_worth) / (self.peak_net_worth + 1e-9)
            self.peak_net_worth = current_nw
            peak_bonus = bonus * 5.0 # Scale bonus to be attractive
        else:
            peak_bonus = 0.0

        drawdown = (self.peak_net_worth - current_nw) / (self.peak_net_worth + 1e-9)

        # --- Force Trade Logic ---
        # Penalty for holding (action 0 = Hold) to break passive deadlock
        hold_penalty = 0.0
        trade_bonus = 0.0
        sell_bonus = 0.0
        if self.last_action == 0:
            hold_penalty = 0.001 # Small penalty for being passive
        elif self.last_action == 2:
            sell_bonus = self.sell_bonus # Bonus for selling into strength
        elif self.last_action is not None:
            trade_bonus = 0.002 # Reward for actually trading

        # Reward scaling: multiply by 10 to make profit signals stronger than the "safe" hold signal
        return float((diff_sharpe - (self.lambda_dd * drawdown) + peak_bonus - hold_penalty + trade_bonus + sell_bonus) * 10.0)

    def reset(self) -> None:
        self.A = 0.0
        self.B = 0.0
        self.peak_net_worth = -np.inf
        self.prev_nw = None

    def on_action(self, action):
        self.last_action = action
