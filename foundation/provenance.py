import logging
import json
import os
from datetime import datetime

def log_provenance(event: str, details: dict, log_dir="log"):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "provenance.log")
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "event": event,
        "details": details
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    logging.info(f"Provenance logged: {event}")
