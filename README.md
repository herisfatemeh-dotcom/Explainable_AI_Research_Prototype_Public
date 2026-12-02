# Human-Centered Explainable AI for Pneumonia Detection

**Human-Centered Research Extension by Fatemeh E. Heris**

Computer Engineering | HCI | Explainable AI | Human-AI Interaction

## Project Overview

This project is a human-centered AI research prototype designed to explore how visual explanations, confidence indicators, and interactive feedback can support human understanding and trust in AI-assisted medical image analysis.

The main motivation behind this project is to make AI predictions more understandable, transparent, and interactive for users.

## Research Motivation

Although artificial intelligence can provide predictions, users may not always understand how these decisions are made or how much they should trust them.

This prototype explores the relationship between AI explainability, uncertainty communication, and human trust.

## Research Questions

- How do visual explanations influence user trust in AI predictions?
- How does uncertainty communication affect user confidence?
- Can interactive feedback help evaluate the usefulness of AI explanations?

## Key Features

- Interactive chest X-ray analysis
- AI-generated predictions
- Grad-CAM visual explanations
- Prediction confidence visualization
- Model uncertainty communication
- Human feedback collection
- User trust evaluation
- Explanation helpfulness assessment
- Interactive research dashboard
- CSV data export

## Human-Centered Design

The interface is designed around four main stages:

1. Chest X-Ray Selection
2. AI Prediction and Visual Explanation
3. Human Feedback and Trust Evaluation
4. Research Feedback Dashboard

## Technical Implementation

- Python
- Streamlit
- TensorFlow and Keras
- EfficientNetB0
- Grad-CAM
- Pandas

## My Contributions

My work focuses on extending an existing image classification system into an interactive, human-centered research prototype.

The main contributions include interface customization, confidence and uncertainty communication, structured user feedback, trust evaluation, and research data visualization.

## Current Status

The functional prototype has been implemented and initially tested. Formal user studies and systematic evaluation are planned as future research activities.

## Future Work

- Conduct user studies.
- Evaluate perceived trust and explanation usefulness.
- Compare different explanation presentation methods.
- Investigate adaptive and personalized AI explanations.
- Improve interface usability based on user feedback.

## Limitations

This prototype is intended exclusively for educational and research purposes. It has not been clinically validated and must not be used for medical diagnosis.

## Acknowledgments

The underlying pneumonia classification model and original Grad-CAM implementation are based on the open-source project by AnkitSaxena-AI.

Original repository:
https://github.com/AnkitSaxena-AI/chest-xray-pneumonia-detection

The original project documentation and copyright notice are preserved in [Original_Documentation.md](Original_Documentation.md) and [LICENSE](LICENSE). The pretrained model, original training notebook, baseline evaluation results and original Grad-CAM implementation are credited to Ankit Saxena; they are not claimed as original training or evaluation work by the extension author. AI-assisted development was used for the research extension.

Ankit Saxena confirmed by email that the original software and documentation may be extended and published under the MIT License. This permission does not automatically cover all model weights or third-party assets. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The public source-only release excludes the trained model and unverified image assets.

## Run Locally

See [STEPS.md](STEPS.md) for Windows setup and local execution. The prototype was initially tested locally; no hosted deployment or clinical validation is claimed.

## Prototype Demonstration

The interface was tested locally. Screenshots containing medical images or other unverified assets are omitted from this source-only release. Dashboard demonstration data are not formal research results.

## Dataset Attribution

Dataset: Chest X-Ray Images (Pneumonia)

Original source: Kermany et al. (2018)

https://data.mendeley.com/datasets/rscbjbr9sj/2

Kaggle dataset:

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
The dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). The original project author confirmed that the six bundled sample X-ray images originate from this dataset; redistribution requires preservation of the dataset attribution and CC BY 4.0 license information.


https://creativecommons.org/licenses/by/4.0/

Images are used for educational and research demonstration purposes. Images may be resized and displayed with Grad-CAM overlays.

This prototype is not intended for clinical diagnosis.

## References

- Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.e9. https://doi.org/10.1016/j.cell.2018.02.010
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. https://arxiv.org/abs/1905.11946
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. https://arxiv.org/abs/1610.02391
