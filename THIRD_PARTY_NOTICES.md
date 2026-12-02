# Third-party notices and provenance

## Original software and documentation
Ankit Saxena, Copyright (c) 2026. MIT License; see LICENSE. Original repository: https://github.com/AnkitSaxena-AI/chest-xray-pneumonia-detection . The original author confirmed permission to extend and publish his original code under MIT by email. This does not constitute a blanket license for model weights or third-party assets.

## TensorFlow, Keras and EfficientNet
TensorFlow and Keras software: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Upstream sources: https://github.com/tensorflow/tensorflow and https://github.com/keras-team/keras . EfficientNet implementation: https://github.com/keras-team/tf-keras/blob/master/tf_keras/applications/efficientnet.py . These are software notices, not a determination of rights in the trained weights. EfficientNet reference: Tan and Le (2019), https://arxiv.org/abs/1905.11946 . Keras model documentation: https://keras.io/api/applications/efficientnet/efficientnet_models/ .

## Model artifact
The upstream pneumonia_efficientnet.keras model uses ImageNet-pretrained EfficientNetB0 weights fine-tuned on chest X-rays. The extension author did not train or independently evaluate this model. Redistribution rights in the exact pretrained and fine-tuned weights have not been established. The public source-only release excludes the artifact. Upstream location: https://github.com/AnkitSaxena-AI/chest-xray-pneumonia-detection/blob/main/app/pneumonia_efficientnet.keras . Consult applicable terms before obtaining or redistributing it.

## Dataset and images
Chest X-Ray Images (Pneumonia), Kermany et al. (2018). Source: https://data.mendeley.com/datasets/rscbjbr9sj/2 ; Kaggle mirror: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia . Dataset license as identified by its publishers: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Cite Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell. https://doi.org/10.1016/j.cell.2018.02.010 . Display transformations may include resizing and Grad-CAM overlays; disclose actual modifications when distributing images. The six upstream sample files and derived image assets are excluded from this public release pending verification of individual provenance and rights. Do not publish identifiable patient information.

## Grad-CAM
Original implementation credited to Ankit Saxena. Method: Selvaraju et al. (2017), https://arxiv.org/abs/1610.02391 .

This notice does not grant additional rights. Dependencies remain subject to their own terms. Research and education only; not clinically validated.
