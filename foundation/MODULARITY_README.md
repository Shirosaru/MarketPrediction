# Modular and Pluggable Design

The foundation module is structured for modularity and plugability:

- Each core function (data loading, normalization, signals, clustering, storage) is in its own file.
- Configuration is centralized in config.yaml and loaded via foundation.load_config().
- Caching, provenance, and validation are implemented as reusable utilities.
- CLI entry points are provided in foundation/cli.py.

## How to Add a New Module
1. Create a new .py file in foundation/ (e.g., mymodule.py).
2. Add your logic and docstrings.
3. Register your module in the CLI or import as needed.

## How to Add a Plugin
- Plugins can be added as new modules or as classes/functions that follow a standard interface.
- For example, to add a new data fetcher, subclass DataFetcher or add a new fetcher module.

## Example: Adding a Custom Signal
1. Create foundation/signals_custom.py
2. Define your signal function(s) with docstrings.
3. Import and use in your pipeline or CLI.

## Extending the CLI
- Add new tasks to the cli() function in foundation/cli.py.

## Testing
- Add tests in tests/ for each new module or plugin.

## Best Practices
- Use logging, validation, and provenance utilities for all new modules.
- Keep modules focused and composable.
