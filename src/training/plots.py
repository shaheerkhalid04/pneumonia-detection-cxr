"""Loss, learning-curve and regularization plots."""
import matplotlib.pyplot as plt


def _finish(fig, ax, save_to, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_to, dpi=120)
    plt.close(fig)
    return save_to


def loss_curve(history, save_to, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["cv_loss"], label="cross-validation")
    kept = history
    if "phase" in history:  # two-phase training: the final weights come from the last phase
        kept = history[history["phase"] == history["phase"].iloc[-1]]
        ax.axvline(kept["epoch"].iloc[0] - 0.5, color="black", linestyle="--", label="unfreeze")
    best = history.loc[kept["cv_loss"].idxmin(), "epoch"]
    ax.axvline(best, color="grey", linestyle=":", label=f"restored epoch {best}")
    return _finish(fig, ax, save_to, title, "epoch", "class-weighted cross-entropy")


def learning_curve(curve, save_to, title, target):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, name in zip(axes, ("error", "balanced_error"), ("error", "balanced error")):
        ax.plot(curve["train_images"], curve[f"train_{metric}"], "o-", label="train")
        ax.plot(curve["train_images"], curve[f"cv_{metric}"], "o-", label="cross-validation")
        if metric == "balanced_error":
            ax.axhline(target, color="grey", linestyle="--", label=f"target {target:.0%}")
        ax.set(title=f"{title}: {name}", xlabel="training images", ylabel=name, ylim=(0, None))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(save_to, dpi=120)
    plt.close(fig)
    return save_to


def sweep_curve(sweep, column, save_to, title, xlabel):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep[column], sweep["train_balanced_error"], "o-", label="train")
    ax.plot(sweep[column], sweep["cv_balanced_error"], "o-", label="cross-validation")
    ax.set_xscale("log")
    return _finish(fig, ax, save_to, title, xlabel, "balanced error")
