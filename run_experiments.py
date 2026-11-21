"""
run_experiments.py
Runs 3 reward cases x 3 seeds = 9 training runs total.
Logs everything to training_history.md for comparison.
"""

import sys
import os
import yaml
import subprocess
import time
from datetime import datetime

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

REWARD_CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "reward.yaml")

# Define the 3 reward cases to test
CASES = [
    {
        "name": "Case_A_Conservative",
        "lambda_drawdown": 0.5,
        "ema_eta": 0.01,
        "clip_value": 1.0,
        "description": "High drawdown penalty (0.5) - capital preservation focus",
    },
    {
        "name": "Case_B_Balanced",
        "lambda_drawdown": 0.1,
        "ema_eta": 0.01,
        "clip_value": 1.0,
        "description": "Moderate drawdown penalty (0.1) - balanced risk/reward",
    },
    {
        "name": "Case_C_Aggressive",
        "lambda_drawdown": 0.01,
        "ema_eta": 0.01,
        "clip_value": 1.0,
        "description": "Low drawdown penalty (0.01) - profit-seeking focus",
    },
]

SEEDS = [42, 123, 777]

TRAIN_START = "2014-01-01"
TRAIN_END = "2020-12-31"
VAL_START = "2021-01-01"
VAL_END = "2022-12-31"
TEST_START = "2023-01-01"
TEST_END = "2024-12-31"
TIMESTEPS = 1000000


def write_reward_config(lambda_drawdown, ema_eta, clip_value):
    """Overwrite configs/reward.yaml with the given values."""
    config = {
        "lambda_drawdown": lambda_drawdown,
        "ema_eta": ema_eta,
        "clip_value": clip_value,
        "baseline_reward": "raw_return",
    }
    with open(REWARD_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    print(f"[CONFIG] Wrote reward.yaml: lambda={lambda_drawdown}, eta={ema_eta}")


def run_single(seed, case):
    """Run train_ppo.py as a subprocess for one seed/case combo."""
    cmd = [
        sys.executable,
        os.path.join(REPO_ROOT, "src", "evotrade", "agents", "train_ppo.py"),
    ]
    # We pass parameters by temporarily editing reward.yaml and editing the
    # __main__ block is not parameterized, so we instead call the function
    # directly via a small inline Python snippet.
    snippet = f"""
import sys
sys.path.insert(0, r'{REPO_ROOT}')
from src.evotrade.agents.train_ppo import train_ppo_professional

train_ppo_professional(
    symbol="RELIANCE",
    train_start="{TRAIN_START}",
    train_end="{TRAIN_END}",
    val_start="{VAL_START}",
    val_end="{VAL_END}",
    test_start="{TEST_START}",
    test_end="{TEST_END}",
    seed={seed},
    total_timesteps={TIMESTEPS},
)
"""
    snippet_path = os.path.join(REPO_ROOT, "_run_snippet.py")
    with open(snippet_path, "w", encoding="utf-8") as f:
        f.write(snippet)

    print(f"\n{'='*60}")
    print(f"RUN: {case['name']} | Seed: {seed}")
    print(f"{'='*60}")
    start = time.time()

    result = subprocess.run(
        [sys.executable, snippet_path],
        capture_output=True,
        text=True,
    )

    elapsed = time.time() - start
    print(f"[DONE] Elapsed: {elapsed:.1f}s")

    if result.returncode != 0:
        print(f"[ERROR] Run failed for {case['name']} seed {seed}")
        print(result.stderr[-2000:] if result.stderr else "No stderr")
        return False

    # Print last 10 lines of stdout for quick feedback
    lines = result.stdout.strip().splitlines()
    for line in lines[-10:]:
        if line.strip():
            print(line)
    return True


def main():
    print("=" * 60)
    print("EVO TRADE EXPERIMENT RUNNER")
    print(f"Cases: {len(CASES)} | Seeds per case: {len(SEEDS)} | Total runs: {len(CASES)*len(SEEDS)}")
    print("=" * 60)

    total_runs = len(CASES) * len(SEEDS)
    run_count = 0

    for case in CASES:
        write_reward_config(
            case["lambda_drawdown"],
            case["ema_eta"],
            case["clip_value"],
        )
        print(f"\n>>> Started {case['name']}: {case['description']}")

        for seed in SEEDS:
            run_count += 1
            print(f"\n[Progress] {run_count}/{total_runs}")
            success = run_single(seed, case)
            if not success:
                print(f"[WARNING] Run {run_count} failed, continuing...")

    print("\n" + "=" * 60)
    print("ALL RUNS COMPLETE")
    print("Check training_history.md for results comparison.")
    print("=" * 60)


if __name__ == "__main__":
    main()
