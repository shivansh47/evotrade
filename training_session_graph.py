import re
import sys
import matplotlib
matplotlib.use('TkAgg')  # Interactive GUI backend - launches window
import matplotlib.pyplot as plt

LOG_PATH = "training_history.md"


def parse_training_history(path=LOG_PATH, single_stock_only=True, symbol=None):
    """
    Read training_history.md markdown table and return lists of metrics.

    Parameters
    ----------
    path : str
        Path to the markdown log file.
    single_stock_only : bool
        If True, only include rows where Symbols column has exactly one ticker
        (no commas). If False, include all rows.
    symbol : str or None
        If provided, only include rows matching this specific symbol.
    """
    sessions = []
    dates = []
    final_worths = []
    pnls = []
    sharpes = []
    max_dds = []
    symbols_used = []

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

        # Determine column positions based on header content
        # Format: | Date | Symbols | Train | Val | Test | Final Worth | Total P&L | Sharpe | Max DD | Seed | Notes |
        # Index:   0       1         2     3     4      5             6           7       8       9     10
        try:
            date = cells[0]
            sym_col = cells[1] if len(cells) > 1 else ""
            final_worth = float(cells[5])
            pnl = float(cells[6])
            sharpe = float(cells[7])
            # Max DD may be "0.15" or "14.08%" - strip % if present
            max_dd_str = cells[8].replace("%", "").strip()
            max_dd = float(max_dd_str)
        except (ValueError, IndexError):
            continue

        # Filter: single stock only (no comma in symbol column)
        if single_stock_only:
            if "," in sym_col:
                continue  # Skip multi-stock entries

        # Filter: specific symbol match
        if symbol is not None:
            if sym_col.strip().lower() != symbol.strip().lower():
                continue

        sessions.append(date)
        dates.append(date)
        final_worths.append(final_worth)
        pnls.append(pnl)
        sharpes.append(sharpe)
        max_dds.append(max_dd)
        symbols_used.append(sym_col)

    return sessions, dates, final_worths, pnls, sharpes, max_dds, symbols_used


def main():
    # Parse command line args for optional symbol filter
    single_stock_only = True
    symbol_filter = None

    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg == "all":
            single_stock_only = False
        elif arg == "single":
            single_stock_only = True
        else:
            symbol_filter = arg  # e.g., RELIANCE

    sessions, dates, final_worths, pnls, sharpes, max_dds, symbols_used = parse_training_history(
        single_stock_only=single_stock_only,
        symbol=symbol_filter,
    )

    if len(sessions) == 0:
        filter_desc = f" (symbol={symbol_filter})" if symbol_filter else ""
        filter_desc += " [single stock only]" if single_stock_only else " [all sessions]"
        print(f"No training data found in {LOG_PATH}{filter_desc}")
        return

    # Session labels for x-axis
    session_labels = [f"S{i+1}" for i in range(len(sessions))]

    # Title based on filter
    if symbol_filter:
        title = f"PPO Training Session Growth ({symbol_filter.upper()})"
    elif single_stock_only:
        title = "PPO Training Session Growth (Single Stock)"
    else:
        title = "PPO Training Session Growth (All Sessions)"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # --- Panel 1: Final Worth ---
    ax = axes[0, 0]
    ax.plot(session_labels, final_worths, marker="o", color="green", linewidth=2, markersize=6)
    ax.axhline(10000, color="gray", linestyle="--", linewidth=1, label="Initial Cash (INR10,000)")
    for i, v in enumerate(final_worths):
        ax.annotate(f"INR{v:,.0f}", (session_labels[i], v), textcoords="offset points",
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
        ax.annotate(f"INR{v:,.0f}", (session_labels[i], v), textcoords="offset points",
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
    if symbol_filter:
        out_name = f"training_session_graph_{symbol_filter.lower()}.png"
    elif not single_stock_only:
        out_name = "training_session_graph_all.png"
    else:
        out_name = "training_session_graph_single_stock.png"
    plt.savefig(out_name, dpi=150)
    print(f"Saved: {out_name}")
    print(f"Sessions plotted: {len(sessions)}")
    print(f"Symbols: {sorted(set(symbols_used))}")
    print("Close the plot window to exit...")
    plt.show()


if __name__ == "__main__":
    main()
