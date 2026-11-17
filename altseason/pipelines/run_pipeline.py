import subprocess
import os
import sys

def run_command(command, cwd=None, env=None):
    """Runs a shell command and prints the output."""
    print(f"Running: {command}")
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            shell=True,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {command}")
        print(e.stdout)
        print(e.stderr, file=sys.stderr)
        sys.exit(1)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Update Data
    print("Step 1: Updating Data...")
    update_script_dir = os.path.join(base_dir, "bitstamp-btcusd-minute-data")
    # Use pushd to handle UNC paths (cmd.exe requires this to mount a temporary drive)
    command = f'pushd "{update_script_dir}" && python scripts/update_data.py && popd'
    run_command(command)
    
    # 2. Combine Data
    print("\nStep 2: Combining Data...")
    # concat_data.py is in the base directory
    command = f'pushd "{base_dir}" && python concat_data.py && popd'
    run_command(command)
    
    # 3. Train Model
    print("\nStep 3: Training Model...")
    train_command = f'pushd "{base_dir}" && python -m altseason.train_gmma --data bitstamp-btcusd-minute-data/data/btcusd_combined.csv && popd'
    run_command(train_command)
    
    print("\nPipeline completed successfully!")

if __name__ == "__main__":
    main()
