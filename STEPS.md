# Run the Human-Centered Research Prototype Locally

This extension builds on [Ankit Saxena’s original pneumonia detection project](https://github.com/AnkitSaxena-AI/chest-xray-pneumonia-detection). It uses the existing pretrained EfficientNetB0 model and original Grad-CAM implementation. Retraining is not required for local execution. No independent model training or clinical evaluation is claimed.

## 1. Setup on Windows

Open PowerShell or the VS Code terminal in the repository root. Python 3.13 was used for the initial local test.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Run the application

Ensure that the authorized pretrained model is available at `app/pneumonia_efficientnet.keras`. The public source-only release does not include this file. See the upstream model page at https://github.com/AnkitSaxena-AI/chest-xray-pneumonia-detection/blob/main/app/pneumonia_efficientnet.keras and obtain a local copy only when permitted by the applicable upstream terms. Alternatively, consult the original training notebook. Use only authorized local images; bundled samples are omitted.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Open http://localhost:8501 if the browser does not open automatically.

## 3. Explore the research interface

- Select an authorized demonstration image or upload an image you have permission to use.
- Inspect the prediction, confidence presentation and Grad-CAM visualization.
- Explore the feedback form and research dashboard. Demonstration data are not formal research results.
- Do not upload identifiable patient information or publish private feedback.

## 4. Original training workflow (reference only)

The upstream project provides `notebooks/Pneumonia_Detection_Colab.ipynb` for training, evaluation and generating figures using the Kaggle dataset. See [Original_Documentation.md](Original_Documentation.md) and the upstream repository for details. Keep any Kaggle API credentials private; never commit `kaggle.json` or other secrets. Original model metrics must be attributed to the upstream author.

## 5. Before public distribution

Retain the original MIT copyright notice and license. Verify redistribution rights for pretrained weights, sample images and derived figures separately; exclude assets whose permissions cannot be established. Do not commit `.venv`, credentials or private feedback.

Educational and research prototype only. Not clinically validated; not for medical diagnosis.
