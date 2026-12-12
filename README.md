# Diabetic retinopathy grading with an ordinal head and explanation maps

Grades retinal fundus photographs on the 0–4 diabetic retinopathy (DR) scale
(APTOS 2019, 3,662 images). The model treats the grades as ordered, so a
mistake by one grade costs less than a mistake by four, and each prediction
can be shown with a map of the image regions that drove it.

Built as UCL MSc coursework (COMP0172, December 2025).

## Result

Stratified 80/20 split (`random_state=42`), 733 validation images, model
`models/cdfam_resnet_dorn_stable.pth`, evaluated in
[`notebooks/eval_dorn.ipynb`](notebooks/eval_dorn.ipynb):

| Evaluation | Quadratic weighted kappa | Accuracy |
|---|---|---|
| Single pass | 0.856 | 79.7% |
| Test-time augmentation (4 flips, averaged) | **0.861** | 79.8% |

Per-class recall with test-time augmentation: No DR 0.98, Mild 0.41,
Moderate 0.81, Severe 0.51, Proliferative 0.37. The rare severe grades are
where the model is weakest.

## Model

- **Input: 5 channels.** RGB, plus a CLAHE contrast-enhanced channel and a
  Laplacian edge channel (`src/preprocessing.py`).
- **Backbone:** ImageNet ResNet-18 with its first convolution widened to 5
  channels; layers up to `layer2` frozen (`src/models.py`, `CDFAMModel`).
- **Channel attention:** a squeeze-and-excitation block on the 128-channel
  feature map before `layer3`.
- **Ordinal head:** a DORN-style output of 4 cumulative probabilities
  (P(grade > k)), decoded to a grade by `src/losses.py::dorn_to_class`.

## Explanations

- Grad-CAM and Grad-CAM++ on the main model (`src/gradcam.py`,
  `src/visualisation.py`).
- A second 5-channel ResNet-18 with a standard classification head
  (`src/explainer_resnet.py`), trained with an extra loss that pulls its
  intermediate features towards the main model's, so that Integrated
  Gradients (Captum) can be run on it (`explainability/`). Best validation
  accuracy 82.8%.
- `explainability/main_interpret.ipynb` compares the two maps for one image
  and reports their agreement (IoU 0.12 at a 0.8 threshold, normalised
  Jaccard 0.24). One image is an illustration, not a measurement.

## Limitations

- One split, one run; no confidence intervals.
- The split is by image, not by patient (APTOS does not publish patient IDs),
  and the same validation set was used to pick checkpoints, so the scores
  are likely somewhat optimistic.
- No external validation on another camera or dataset.
- No uncertainty estimate or referral rule is implemented yet.

## Layout

    src/            preprocessing, models, losses, metrics, Grad-CAM
    notebooks/      preprocessing, training, evaluation, explanation analysis
    explainability/ cross-model saliency comparison
    models/         trained main-model checkpoints
    weights/        trained explainer checkpoints
    data/           download instructions (data not included)

## Setup

    git clone https://github.com/nehamungale/DR-fundus-classification.git
    cd DR-fundus-classification
    pip install -r requirements.txt   # explainability notebooks also need captum

Download APTOS 2019 as described in [`data/README.md`](data/README.md), then
run `notebooks/data_preprocessing.ipynb` before the training or evaluation
notebooks.
