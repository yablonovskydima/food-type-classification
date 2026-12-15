# Food Classifier

Classifies a food photo into one of the 11 [Food-11](https://www.kaggle.com/datasets/trolukovich/food11-image-dataset)
categories: Bread, Dairy product, Dessert, Egg, Fried food, Meat, Noodles/Pasta, Rice, Seafood,
Soup, Vegetable/Fruit.

The main model is **ResNet-18 trained from scratch**. The same architecture fine-tuned from
**ImageNet weights** is trained as a reference to show what pretraining adds.

Live demo: **[food-type-classification.streamlit.app](https://food-type-classification.streamlit.app/)** ·
How to run everything: **[USAGE.md](USAGE.md)**.

## Approach

- **Data** — Food-11 contains ~630 duplicate images across splits (564 test photos also appear
  in training/validation). They are removed, so the test set does not leak. Images are resized
  to a 256 px shorter side. Final split: 9,856 train / 3,374 validation / 2,783 test.
- **Training** — PyTorch, own training loop: strong augmentation, class-weighted loss for the
  imbalanced classes, label smoothing, mixed precision, validation every epoch, best model by
  validation macro-F1. Settings live in `configs/*.yaml`.
- **Tuning** — a sweep of short runs (learning rate, batch size, input size, augmentation
  strength, MixUp/CutMix) compared on validation macro-F1; `configs/tuning/scratch.yaml`.
- **Evaluation** — accuracy, top-3, macro-F1, per-class precision/recall/ROC-AUC, confusion
  matrix and Grad-CAM of the most confident mistakes. The test split is used once per final model.
- **Serving** — every trained model is exported to ONNX; the command-line prediction, FastAPI
  service, Streamlit demo (also hosted on Streamlit Community Cloud) and Docker images run it with
  ONNX Runtime, without PyTorch (same predictions, ~1.5x faster on CPU). Both trained models are
  published in the `v1.0` GitHub Release and downloaded with `scripts/download_model.py`.

## Results

Trained on an RTX 3050; best epoch chosen by validation macro-F1. Test = held-out split
(2,783 images), evaluated once per final model.

| Model | Training time | Epochs (best) | Val macro-F1 | Test accuracy | Test top-3 | Test macro-F1 |
|-------|---------------|---------------|--------------|---------------|------------|---------------|
| ResNet-18 from scratch | 28.6 min | 80 (80) | 0.862 | 0.866 | 0.961 | **0.872** |
| ResNet-18 ImageNet-pretrained | 10.2 min | 25 (22) | 0.917 | 0.919 | 0.979 | **0.923** |

- Pretraining adds ~5 points of macro-F1 and reaches the from-scratch result after the first
  epoch, in about a third of the training time.
- Hardest classes for both models: Bread, Dessert, Dairy product. Most frequent mistakes:
  Egg → Bread (golden fried surfaces), Dessert → Dairy product (ice cream vs yogurt),
  Dessert → Soup/Meat. Grad-CAM shows the models look at the food, not the plate or background.
- An earlier from-scratch run stopped early at epoch 44/80 reached only 0.720 val macro-F1:
  OneCycle gains most in its final low learning-rate epochs, so early stopping is off for it.

## Project structure

```
configs/      experiment configs and tuning sweeps
scripts/      all commands (data, training, evaluation, prediction, export)
src/          data, models, training, evaluation, inference
app/          FastAPI service (api/) and Streamlit demo (ui/)
docker/       container healthcheck and smoke test
notebooks/    exploratory data analysis
tests/        unit and integration tests
```

Generated folders (git-ignored): `data/`, `checkpoints/`, `runs/`, `reports/`.

## Tech stack

Python 3.13 · uv · PyTorch / torchvision · scikit-learn · TensorBoard · FastAPI · Streamlit ·
ONNX Runtime · Docker

## License

Code: MIT. Dataset: Food-11, MMSPG, EPFL — Singla A., Yuan L., Ebrahimi T., *Food/Non-food Image
Classification and Food Categorization using Pre-Trained GoogLeNet Model*, MADiMa 2016.
