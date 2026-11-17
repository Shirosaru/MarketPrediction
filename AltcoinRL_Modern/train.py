import os
import argparse
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import CheckpointCallback

from env import AltcoinTradingEnv
from data_loader import load_and_preprocess_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to CSV data file (e.g. btcusd_combined.csv)')
    parser.add_argument('--timesteps', type=int, default=100000, help='Total training timesteps')
    parser.add_argument('--output', type=str, default='altcoin_rl_agent', help='Output model filename')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cpu, cuda, auto)')
    args = parser.parse_args()

    # Load Data
    df = load_and_preprocess_data(args.data)
    
    # Split Train/Test (Simple split)
    train_size = int(len(df) * 0.8)
    df_train = df.iloc[:train_size]
    df_test = df.iloc[train_size:]
    
    print(f"Training on {len(df_train)} steps, Testing on {len(df_test)} steps.")

    # Create Environment
    # Skip evaluation if test set is too small (< 30 rows for LSTM)
    min_rows_for_eval = 30
    skip_eval = len(df_test) < min_rows_for_eval
    
    if skip_eval:
        print(f"WARNING: Test set has only {len(df_test)} rows, skipping evaluation (need {min_rows_for_eval}+ rows for LSTM)")
    
    # Vectorized environment is recommended for performance
    env = DummyVecEnv([lambda: AltcoinTradingEnv(df_train)])
    if not skip_eval:
        eval_env = DummyVecEnv([lambda: AltcoinTradingEnv(df_test)])

    # Initialize RecurrentPPO
    # MlpLstmPolicy: LSTM + MLP
    model = RecurrentPPO(
        "MlpLstmPolicy", 
        env, 
        verbose=1,
        learning_rate=3e-4,
        n_steps=128, # batch_size for LSTM updates usually larger than standard PPO
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log="./tensorboard_logs/",
        device=args.device
    )

    # Callbacks
    # Ensure checkpoints live inside the package directory (not the cwd)
    checkpoint_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=checkpoint_dir,
                                             name_prefix='rl_model')

    # Train
    print("Starting training...")
    model.learn(total_timesteps=args.timesteps, callback=checkpoint_callback)
    
    # Save
    model.save(args.output)
    print(f"Model saved to {args.output}.zip")

    # Evaluate
    if not skip_eval:
        print("Evaluating on test set...")
        mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
        print(f"Mean reward: {mean_reward} +/- {std_reward}")
    else:
        print("Skipping evaluation due to small test set size")


if __name__ == "__main__":
    main()
