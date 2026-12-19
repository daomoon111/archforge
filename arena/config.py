"""Central path & isolation configuration for the archforge A/B Arena.

Isolation invariants:
- `DEFAULT_RAW_WS` lives OUTSIDE the git repository and OUTSIDE the Google Drive exchange folder.
- `DEFAULT_SECRETS_DIR` (blind-judge `reveal_key.json`) lives strictly locally, NEVER inside `exchange_dir`.
- `DEFAULT_EXCHANGE_DIR` is the lightweight Google Drive synced handoff folder (prompts, submissions,
  anonymized 2x3 contact sheets, and final reports).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_FILE = REPO_ROOT / "arena" / "tasks.json"

# Local-only non-synced directories (outside git repo)
DEFAULT_RAW_WS = REPO_ROOT.parent / "arena_raw_ws"
DEFAULT_RUNS_DIR = REPO_ROOT.parent / "arena_runs"
DEFAULT_SECRETS_DIR = REPO_ROOT.parent / "arena_secrets"

# Lightweight exchange bus (override via ARCHFORGE_EXCHANGE_DIR for Drive/synced folders)
DEFAULT_EXCHANGE_DIR = Path(
    os.environ.get("ARCHFORGE_EXCHANGE_DIR", str(REPO_ROOT.parent / "arena_exchange"))
)


def is_subpath(child: Path, parent: Path) -> bool:
    """Return True if `child` resolves inside (or equal to) `parent`."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def assert_isolated_secrets(secrets_dir: Path, exchange_dir: Path) -> None:
    """Enforce Red Line #4: reveal_key.json must never be written into the synced exchange folder."""
    if is_subpath(secrets_dir, exchange_dir):
        raise ValueError(
            f"Isolation violation: secrets_dir ({secrets_dir}) must NOT be inside exchange_dir ({exchange_dir})"
        )


def ensure_exchange_layout(exchange_dir: Path = DEFAULT_EXCHANGE_DIR) -> dict[str, Path]:
    """Create and return the 4-zone Google Drive exchange directory layout."""
    exchange_dir = Path(exchange_dir)
    paths = {
        "root": exchange_dir,
        "prompts_a": exchange_dir / "01_prompts" / "group_a_raw",
        "prompts_b": exchange_dir / "01_prompts" / "group_b_archforge",
        "prompts_repairs": exchange_dir / "01_prompts" / "repairs",
        "sub_a": exchange_dir / "02_submissions" / "group_a_raw",
        "sub_b": exchange_dir / "02_submissions" / "group_b_archforge",
        "sub_judge": exchange_dir / "02_submissions" / "blind_judge",
        "blind_judge": exchange_dir / "03_blind_judge",
        "reports": exchange_dir / "04_reports",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths
