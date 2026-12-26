# ARGOS Rules
- Task: 3-class PyTorch image forensics classifier (`Real`, `AI_Generated`, `Deepfake_Face`).
- Core stack: `torch`, `torchvision`, `mlflow`, `optuna`, `datasets`, `scikit-learn`, `matplotlib`, `pillow`, `streamlit`.
- MLflow tracking URI MUST be relative: `mlflow.set_tracking_uri("file:./mlruns")`.
- Models: baseline `SimpleCNN` vs transfer-learned `ResNet18` (from `src/model.py`).
- Training runs on Google Colab T4 GPU; `mlflow ui` and `app.py` run offline on Windows CPU.
- Log params, train/val loss, accuracy, macro-F1, confusion matrix PNG, and final model (`mlflow.pytorch.log_model`).
- Export `models/best_argos.pt` (state_dict) and `models/class_names.json` for `app.py`.
