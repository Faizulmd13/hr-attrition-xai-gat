import importlib
import pandas as pd
import torch

packages = [
    "pandas", "numpy", "sklearn", "imblearn", "xgboost", "catboost",
    "lightgbm", "optuna", "torch", "torch_geometric", "networkx",
    "vaderSentiment", "shap", "lime", "dice_ml", "plotly",
    "matplotlib", "streamlit", "apscheduler", "dotenv",
]

failed = []
for pkg in packages:
    try:
        importlib.import_module(pkg)
    except Exception as err:
        failed.append((pkg, f"{type(err).__name__}: {err}"))

print("PyTorch version:", torch.__version__)
if failed:
    print("FAILED IMPORTS:")
    for pkg, err in failed:
        print(f"  - {pkg}: {err}")
else:
    print("All core packages imported successfully.")

df = pd.read_csv("data_graph/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
print("Dataset shape:", df.shape)
print("Attrition counts:", df["Attrition"].value_counts().to_dict())
print(f"Attrition=Yes rate: {(df['Attrition'] == 'Yes').mean():.1%}")
print("Missing values:", int(df.isna().sum().sum()))