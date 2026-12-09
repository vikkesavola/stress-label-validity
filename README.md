# Emotion-Based Stress Labels vs. Human Judgement: A Case Study on Reddit Combi and Dreaddit

[Read the report](project-report.pdf)

## Contents

- `data/raw`: the original datasets (Reddit Combi and Dreaddit)
- `data/processed`: cleaned and split data produced by `notebooks/preprocessing.ipynb`
- `data/results`: model predictions produced by the experiments
- `notebooks`: preprocessing and analysis notebooks
- `scripts`: the experiment scripts
- `figures`: figures produced by the analysis notebooks

## Setup

1. Install UV (Windows): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Restart the terminal
3. Unzip the project and open a terminal in its root folder
4. Sync the project's dependencies with the environment: `uv sync`

To open the notebooks, run `uv run jupyter lab`. Run the scripts from inside the `scripts` folder.

## Running

The processed data and all results are already included, so all of these are optional.

1. Preprocessing: run `notebooks/preprocessing.ipynb`. The results are in `data/processed`.
2. Experiment 1 (emotion classifier predictions): in the `scripts` folder, run `uv run python predict_emotions.py`. The predictions are written to `data/results`.
3. Analysis of experiment 1: run `notebooks/1_analysis.ipynb`.
4. Experiment 2 (fine-tuning DistilBERT) is run in Google Colab with a GPU. Upload the project folder to Google Drive as `Colab Notebooks/stress-project`, open `notebooks/colab_finetune.ipynb` in Colab and run all cells. The four prediction files are written to `data/results` in Drive. Alternatively, if a GPU is available, it is possible to only change the paths.
5. Analysis of experiment 2 (including the TF-IDF and logistic regression baseline): run `notebooks/2_analysis.ipynb`.
