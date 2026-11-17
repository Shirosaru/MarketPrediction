# Backtesting Integration

The foundation CLI now supports running backtests after universe generation.

## Usage

To generate the universe and run backtesting:

    python foundation/cli.py universe --backtest

This will call altseason.backtest.run_backtest with the validated universe DataFrame.

## Requirements
- altseason/backtest.py must define a function:

      def run_backtest(df):
          ...

## Troubleshooting
- If the backtest module is missing, a warning will be logged.
- Any errors during backtesting will be logged as errors.

## Extending
- Add more CLI tasks or backtesting options in foundation/cli.py.
