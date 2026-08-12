import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

model = joblib.load("model.joblib")
X_test = pd.read_csv("X_test.csv")

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# Summary bar plot: mean |SHAP value| per feature
plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=15)
plt.tight_layout()
plt.savefig("shap_summary_bar.png", dpi=150, bbox_inches="tight")
plt.close()

# Beeswarm/dot plot: direction + magnitude of impact
plt.figure()
shap.summary_plot(shap_values, X_test, show=False, max_display=15)
plt.tight_layout()
plt.savefig("shap_summary_dot.png", dpi=150, bbox_inches="tight")
plt.close()

# Print top features by mean absolute SHAP value
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
feature_importance = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

print("Top 10 features driving high-cost-claimant predictions:")
print(feature_importance.head(10).to_string(index=False))

feature_importance.to_csv("shap_feature_importance.csv", index=False)
print("\nSaved: shap_summary_bar.png, shap_summary_dot.png, shap_feature_importance.csv")
