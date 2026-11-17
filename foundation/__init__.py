import os
import yaml

def load_config(config_path=None):
    """Load YAML config for foundation module. Defaults to config.yaml in this directory."""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
