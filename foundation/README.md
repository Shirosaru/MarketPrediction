
# Foundation Module Documentation Index

## Overview
- Modular, pluggable design for crypto market analysis and RL research.
- Centralized config, logging, validation, caching, provenance, and CLI.

## Key Docs
- foundation/README.md: General usage, API, and structure
- foundation/CLI_README.md: CLI usage and extension
- foundation/BACKTESTING_README.md: Backtesting integration
- foundation/MODULARITY_README.md: Modularity and plugin guide
- DESIGN_AND_IMPROVEMENT_PLAN.md: Project-wide improvement plan

## Module Docs
- universe.py: Universe selection, config, validation, provenance
- fetchers.py: DataFetcher API, config
- storage.py: FeatureStore, data persistence
- signals.py: Signal computation
- normalization.py: Feature normalization
- clustering.py: Token clustering
- validation.py: Pandera schema validation
- cache.py: Caching utilities
- provenance.py: Audit/provenance logging
- cli.py: CLI entry points

## Usage

Import and use the relevant classes/functions in your pipeline scripts:

```python
from foundation.universe import get_market_data, filter_universe
from foundation.fetchers import DataFetcher
from foundation.storage import FeatureStore
```

## CLI

See foundation/CLI_README.md for usage. Example:

	python foundation/cli.py universe --backtest

## Testing

Run all tests with pytest:

	pytest tests/

## Configuration

Edit `foundation/config.yaml` to change API URLs, thresholds, and exclusion lists.

## How to Extend
- Add new modules/plugins as described in MODULARITY_README.md
- Add CLI tasks in cli.py
- Add tests in tests/

## Best Practices
- Use logging, validation, and provenance in all new code
- Keep modules focused and composable
