# Intel Scenes Customization (DSCI 619 Final Project)

**Carl Megibow | DSCI 619 Deep Learning | Module 8 | Project 8**

Custom PyTorch components (activations, layers, losses and metrics) for scene recognition on the Intel Image Classification dataset (6 classes), compared against a baseline, an augmented model and transfer learning. The fine-tuned ResNet-18 scored best, with 0.9326 test macro-F1 and 93.2% test accuracy.

## Submission details
- **Commit hash for grading:** `e9b844ace0a6b50fd092cbbf5615daf530fc224c`
- **Tag / release:** `v1.0-submission`
- **Repository visibility:** Public
- **Instructor GitHub username(s):** Not needed (public repo)

## Repo layout
```
intel-scenes-customization-final/
├─ README.md
├─ report.md                      # final report (1 to 2 pages)
├─ requirements.txt
├─ .gitignore
├─ data/README.md                 # where to get the dataset
├─ notebooks/Project8_Megibow_Carl.ipynb   # all code, outputs and written analysis
└─ results/                       # ablation table, figures, per-run logs, exported best model
```

## Environment setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
The final runs used a Kaggle GPU notebook (T4, PyTorch 2.11.0). A GPU is strongly recommended, because the ten training runs take about 75 minutes to finish on one.

## Run commands
1. Download the dataset into `data/` (see `data/README.md`).
2. Run the whole notebook from the top:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Project8_Megibow_Carl.ipynb
```
On Kaggle, add the dataset as an input and use **Save Version, Save & Run All**.

## Results
Test-set results for all ten runs (validation macro-F1 chose the best model, and the test set was used once per run):

| Run | Params | Test acc | Test macro-F1 | CPU images/s |
|---|---|---|---|---|
| baseline_cnn | 390,438 | 0.8887 | 0.8905 | 24.4 |
| aug_cnn | 390,438 | 0.8750 | 0.8769 | 24.7 |
| tl_frozen | 11,179,590 | 0.9110 | 0.9128 | 17.2 |
| tl_finetune | 11,179,590 | 0.9317 | 0.9326 | 17.4 |
| act_relu | 1,218,282 | 0.9020 | 0.9030 | 9.0 |
| act_swish | 1,218,290 | 0.9077 | 0.9090 | 7.2 |
| act_hswish | 1,218,282 | 0.9060 | 0.9073 | 7.3 |
| loss_ls01 | 1,218,290 | 0.9040 | 0.9050 | 7.1 |
| loss_focal2 | 1,218,290 | 0.9007 | 0.9021 | 7.0 |
| layer_nores | 1,191,298 | 0.8813 | 0.8834 | 7.0 |

**Best model:** `tl_finetune` (ResNet-18, full fine-tune), test macro-F1 0.9326, 11,179,590 parameters, 44.72 MB

## Artifacts
- **Plots:** `results/figures/` (training curves, all-runs comparison, confusion matrix, misclassified images)
- **Logs:** `results/*_log.csv` (per-epoch metrics for each run) and `results/*_result.json` (final scores for each run)
- **Ablation table:** `results/ablation_table.csv`
- **Checkpoints:** the exported best model is `results/best_model_torchscript.pt`. The weights of the other runs stay out of Git and live in the Kaggle notebook output: [Kaggle notebook](https://www.kaggle.com/code/carlmegibow/notebookaf04c1b971)

## Report
The written report is in [`report.md`](report.md).

## AI use disclosure
I used Claude (Anthropic) for code review, debugging, and documentation help per the course AI policy. The custom components come from my own Project 7 submission, with the class count changed from 10 to 6.
