# Altseason Foundation CLI

This CLI provides entry points for running key tasks in the foundation module.

## Usage

Activate your environment:

    conda activate altseason

Run the CLI:

    python foundation/cli.py universe

## Tasks
- `universe`: Fetch and filter the cryptocurrency universe, validate, and save results.

## Extending
Add new tasks to the `cli` function in foundation/cli.py.

## Requirements
- Python 3.10+
- All dependencies from environment.yml

## Example
    python foundation/cli.py universe

## Troubleshooting
- Ensure your environment is activated.
- Check config.yaml for parameters.
- Logs are output to console.
