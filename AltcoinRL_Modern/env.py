import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class AltcoinTradingEnv(gym.Env):
    """
    Custom Environment that follows gym interface.
    This environment simulates trading based on the provided dataframe features.
    
    Actions:
        0: Hold/Do Nothing
        1: Buy (Enter Long)
        2: Sell (Exit Long)
        
    We simplify to Long-only for now.
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, df, window_size=30, initial_balance=10000.0, fee=0.001):
        super(AltcoinTradingEnv, self).__init__()
        
        self.df = df
        self.df_len = len(df)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.fee = fee
        
        # Action space: 0=Hold, 1=Buy, 2=Sell
        self.action_space = spaces.Discrete(3)
        
        # Observation space
        # We need to determine the number of features
        # We assume df has 'close' and other numeric features computed externally
        # The observation will be a window of the features
        self.feature_cols = [c for c in df.columns if c not in ['date', 'timestamp', 'Date', 'Timestamp']]
        self.n_features = len(self.feature_cols)
        
        # Shape: (window_size, n_features)
        # We use -inf to inf for now, but usually standardized
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.window_size, self.n_features), dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.holdings = 0.0 # Amount of asset held
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.trades = []
        
        # Random start point for training variation (optional but good for overfitting prevention)
        # For validation we might want fixed, but let's handle that with seed if needed
        if seed is not None:
             # Fixed start
             pass
        else:
            # Randomize start index a bit if generic reset (optional), 
            # but usually for sequential training we might process the whole file or chunks.
            # StableBaselines usually handles episode resets. 
            # Let's start from window_size.
            pass

        return self._next_observation(), {}

    def _next_observation(self):
        # Get window of data
        obs = self.df.iloc[self.current_step - self.window_size : self.current_step][self.feature_cols].values
        return obs.astype(np.float32)

    def step(self, action):
        # Execute action
        current_price = self.df.iloc[self.current_step]['close']
        
        reward = 0
        
        # 0: Hold
        # 1: Buy
        # 2: Sell
        
        if action == 1: # Buy
            if self.balance > 0:
                # Buy as much as possible
                amount_to_buy = self.balance / current_price
                cost = amount_to_buy * current_price * self.fee
                self.holdings += (amount_to_buy * current_price - cost) / current_price
                self.balance = 0
                self.trades.append({'step': self.current_step, 'type': 'buy', 'price': current_price})
                
        elif action == 2: # Sell
            if self.holdings > 0:
                # Sell everything
                gross_proceeds = self.holdings * current_price
                cost = gross_proceeds * self.fee
                self.balance += gross_proceeds - cost
                self.holdings = 0
                self.trades.append({'step': self.current_step, 'type': 'sell', 'price': current_price})

        # Update Net Worth
        current_val = self.balance + (self.holdings * current_price)
        
        # Reward function: Change in Net Worth (Log returns or percentage change)
        # A simple reward is (current_net_worth - prev_net_worth) / prev_net_worth
        # But we need to delay reward until trade closes or give continuous feed?
        # Continuous feed is usually better for learning.
        
        reward = (current_val - self.net_worth) / self.net_worth
        # Or magnitude scaling
        reward = reward * 100 # percentage points
        
        self.net_worth = current_val
        if self.net_worth > self.max_net_worth:
            self.max_net_worth = self.net_worth
            
        # Next step
        self.current_step += 1
        
        done = self.current_step >= self.df_len - 1
        truncated = False # Can implement max steps limit if needed

        obs = self._next_observation()
        
        return obs, reward, done, truncated, {'net_worth': self.net_worth}

    def render(self, mode='human'):
        print(f'Step: {self.current_step}, Net Worth: {self.net_worth:.2f}')
