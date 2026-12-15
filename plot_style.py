"""One color and one name per method, used by every figure.
Names match the report: Dyna-Last (was "A"), Dyna-All (was "B", the diary)."""
COLORS = {
    "Q-learning": "#555555",
    "Dyna-Last": "#d62728",
    "Dyna-All": "#1f77b4",
    "Dyna-Window-5": "#9467bd",
    "Dyna-Q+": "#2ca02c",
}
ORDER = ["Q-learning", "Dyna-Last", "Dyna-All", "Dyna-Window-5", "Dyna-Q+"]


def label(n_planning, model_type, model_window=None, kappa=0.0):
    """Turn the CSV columns into the method name used in tables and plots."""
    if n_planning == 0:
        return "Q-learning"
    if kappa and kappa > 0:
        return "Dyna-Q+"
    if model_type == "last":
        return "Dyna-Last"
    if model_type == "counts":
        return "Dyna-All"
    return f"Dyna-Window-{int(model_window)}"
