import re
import matplotlib.pyplot as plt

LOG_PATH = "training_history.md"


def parse_training_history(path=LOG_PATH):
    """Read training_history.md markdown table and return lists of metrics."""
    sessions = []
    dates = []
    final_worths = []
    pnls = []
    sharpes = []
    max_dds = []

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Find table rows (lines starting with | that are not header/separator)
    for line in lines:
        line = line.strip()
        if not line.startswith("|") or "---" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 8:
            continue
        # cells: Date, Symbol, Train Period, Val Period, Test Period, Final Worth, Total P&L, Sharpe, Max DD, ...
        try:
            date = cells[0]
            final_worth = float(cells[5])
            pnl = float(cells[6])
            sharpe = float(cells[7])
            max_dd = float(cells[8])
        except (ValueError, IndexError):
            continue

        sessions.append(date)
        dates.append(date)
        final_worths.append(final_worth)
        pnls.append(pnl)
        sharpes.append(sharpe)
        max_dds.append(max_dd)

    return sessions, dates, final_worths, pnls, sharpes, max_dds


def main():
    sessions, dates, final_worths, pnls, sharpes, max_dds = parse_training_history()

    if len(sessions) == 0:
        print("No training data found in training_history.md")
        return

    # Session labels for x-axis
    session_labels = [f"S{i+1}" for i in range(len(sessions))]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("PPO Training Session Growth (RELIANCE)", fontsize=14, fontweight="bold")

    # --- Panel 1: Final Worth ---
    ax = axes[0, 0]
    ax.plot(session_labels, final_worths, marker="o", color="green", linewidth=2, markersize=6)
    ax.axhline(10000, color="gray", linestyle="--", linewidth=1, label="Initial Cash (₹10,000)")
    for i, v in enumerate(final_worths):
        ax.annotate(f"₹{v:,.0f}", (session_labels[i], v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, fontweight="bold")
    ax.set_title("Final Worth per Session")
    ax.set_ylabel("INR")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    # --- Panel 2: Total P&L ---
    ax = axes[0, 1]
    colors = ["green" if v >= 0 else "red" for v in pnls]
    ax.bar(session_labels, pnls, color=colors, alpha=0.7)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    for i, v in enumerate(pnls):
        ax.annotate(f"₹{v:,.0f}", (session_labels[i], v), textcoords="offset points",
                    xytext=(0, 5 if v >= 0 else -15), ha="center", fontsize=8, fontweight="bold",
                    color="green" if v >= 0 else "red")
    ax.set_title("Total P&L per Session")
    ax.set_ylabel("INR")
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")

    # --- Panel 3: Sharpe Ratio ---
    ax = axes[1, 0]
    ax.plot(session_labels, sharpes, marker="s", color="blue", linewidth=2, markersize=6)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.axhline(1, color="green", linestyle=":", linewidth=1, label="Sharpe = 1.0")
    for i, v in enumerate(sharpes):
        ax.annotate(f"{v:.2f}", (session_labels[i], v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, fontweight="bold")
    ax.set_title("Sharpe Ratio per Session")
    ax.set_ylabel("Sharpe")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    # --- Panel 4: Max Drawdown ---
    ax = axes[1, 1]
    ax.plot(session_labels, max_dds, marker="D", color="red", linewidth=2, markersize=6)
    for i, v in enumerate(max_dds):
        ax.annotate(f"{v:.0%}", (session_labels[i], v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, fontweight="bold")
    ax.set_title("Max Drawdown per Session")
    ax.set_ylabel("Drawdown")
    ax.set_ylim(0, max(max_dds) * 1.2 if max_dds else 1)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("training_session_graph.png", dpi=150)
    print("Saved: training_session_graph.png")
    plt.show()


if __name__ == "__main__":
    main()
