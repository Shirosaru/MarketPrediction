import typer
import logging
from foundation.universe import main as universe_main

def main():
    """CLI entry point for foundation module."""
    logging.basicConfig(level=logging.INFO)
    typer.run(cli)

def cli(
    task: str = typer.Argument(..., help="Task to run: universe, ..."),
    backtest: bool = typer.Option(False, help="Run backtest after universe generation")
):
    if task == "universe":
        universe_main(run_backtest=backtest)
    else:
        logging.error(f"Unknown task: {task}")

if __name__ == "__main__":
    main()
