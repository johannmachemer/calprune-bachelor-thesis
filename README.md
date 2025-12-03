# Calprune (Pruning for Calibration)

This repository was created during the bachelor thesis: `Using Expected Calibration Error as Pruning Criterion for Improved Uncertainty Calibration of Deep Neural Networks in Computer Vision` from Johann Machemer

It contains the approach that was presented in this thesis and all baselines that were used. It also contains everything needed to run the same experiments as in the thesis. 

## Datsets and models
| Dataset/Model | ResNet18 | VGG16 |
|---------------|----------|-------|
| CIFAR-10      | X        | X     |
| CIFAR-100     | X        | X     |
| CUB-200       | X        | X     |

## Main workflow
- The entry point `src/Calprune/main.py` chains together all major steps when you run `uv run python src/Calprune/main.py`.
- First, `transfer_learning_example` fine-tunes a CUB-specific backbone (see section below) and stores the resulting checkpoint inside `./models`.
- Next, `pruning_experiment_example` launches three pruning runs with different random jitters, saves every intermediate checkpoint into `results/<exp_name>`, and immediately evaluates each model with `Accuracy`, `ECE`, `FilterPruningRatio`, and `LayerwiseFilterPruningRatio`.
- Finally, `create_aggregated_plots_example` consumes the generated JSON result files, aggregates the metrics, and writes summary plots (Accuracy/ECE over FilterPruningRatio) to `results/aggregated_all`.

## Transfer learning
- `Trainer.transfer_learning` in `src/Calprune/Trainer.py` adapts either `CUBResNet18` or `CUBVGG16` to the 200 bird classes from CUB-200-2011.
- The helper replaces the final classification layer, trains the model with SGD (label smoothing 0.1) on the CUB train split, and validates after each epoch.
- When `transfer_learning_example` finishes it stores the weights as `./models/ResNet18_CUB.pth`; the VGG variant expects an analogous `./models/VGG16_CUB.pth` file.
- Keep these checkpoints in place before running pruning experiments, since the model wrappers load them automatically during construction.

## Loss functions
- **CrossEntropyLoss** (PyTorch built-in) is used for fine-tuning after each pruning iteration.
- **`MSELogitsLoss`** (`src/Calprune/losses/MSELogitsLoss.py`): converts class indices to one-hot targets and minimizes the mean squared error on logits.
- **`SbEceLoss`** (`src/Calprune/losses/SbEceLoss.py`): differentiable soft-binned ECE with configurable bin count and temperature for calibration-informed pruning.
- **`CombinedSbEceLoss`** (`src/Calprune/losses/CombinedSbEceLoss.py`): wraps any base loss (e.g., CE) and adds the SbEce regularizer weighted by `lambda_ece`.

## Pruning methods
- **`MaxScore` / `MinScore`**: rank convolutional filters by gradient-based scores and prune the highest/lowest scoring filters.
- **`MinAbsScore`**: focuses on filters with the smallest absolute score.
- **`MagnitudePrune`**: classic magnitude-based pruning that removes filters with the smallest weight norms.
- **`RandomPrune`**: samples filters uniformly at random as a baseline.
- MasScore, MinScore and MinAbsScore methods can be paired with the CE, MSE, or SB-ECE pruning losses. Each method supports iterative pruning with intermediate fine-tuning controlled by `iterations`, `pruning_ratio_per_iteration`, `ft_epochs`, and `ft_lr` in `prune_and_safe`.


## Installation and use with uv

### Install uv on Linux
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install dependencies with uv
```
uv pip install .
```

### Start python file
```
uv run python src/Calprune/main.py
```

## Download and use CUB200-2011

1. Download from ```https://data.caltech.edu/records/65de6-vp158```
2. Extract the zip (or upload it to the server and extract it)
3. move the extractet folder in the ./data folder in repo root 

## Download and Install ImageNet Mini

To download and set up the ImageNet Mini dataset, follow these steps:

1. Make sure you have a Kaggle account and have downloaded your `kaggle.json` API token from your Kaggle account settings.
2. Place the `kaggle.json` file in your project root directory.
3. Install the Kaggle CLI if you haven't already:

```bash
pip install kaggle
```

4. Run the following commands in your terminal:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

kaggle datasets download -d ifigotin/imagenetmini-1000
unzip imagenetmini-1000.zip -d imagenet-mini
```

This will download and extract the ImageNet Mini dataset into the `imagenet-mini` directory.
