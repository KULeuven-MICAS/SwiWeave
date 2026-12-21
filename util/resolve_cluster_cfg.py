# SPDX-License-Identifier: Apache-2.0

def bingo_scheduler_enabled(cfg: dict) -> bool:
    """Resolve the scheduler enable independently of the number of clusters."""
    return cfg.get("bingo_scheduler", {}).get("enabled", bool(cfg.get("clusters")))
