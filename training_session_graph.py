import matplotlib.pyplot as plt

# Data
sessions = ["Session 1", "Session 2", "Session 3"]
pnl_values = [-4466.60, -864.51, -283.84]
final_values = [5533.40, 9135.49, 9716.16]

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(
    sessions, pnl_values, marker="o", color="dodgerblue", linewidth=2.5, markersize=8
)

# Annotate points with values
for i, txt in enumerate(pnl_values):
    plt.annotate(
        f"₹{txt:,.2f}",
        (sessions[i], pnl_values[i]),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontweight="bold",
    )

# Formatting
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.title("Trading Agent P&L Growth (RELIANCE Stock)", fontsize=14, pad=15)
plt.xlabel("Training Sessions", fontsize=11)
plt.ylabel("Profit / Loss (INR)", fontsize=11)
plt.grid(True, linestyle=":", alpha=0.6)
plt.ylim(-5000, 500)

plt.tight_layout()
plt.show()