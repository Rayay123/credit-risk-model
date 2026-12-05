# LendingClub Default Risk

This portfolio project predicts whether a LendingClub loan will be charged off using information available when the loan was issued. The main goal is to show a careful credit-risk workflow rather than only report one model score.

## What the project demonstrates

- Defines a complete binary outcome using `Fully Paid` and `Charged Off` loans.
- Excludes payment history, recoveries, later FICO scores, and other post-origination fields that would leak the outcome.
- Uses January-August 2015 for training, September for threshold selection, and October-December for final testing.
- Compares interpretable logistic regression with a random forest.
- Reports ROC-AUC, average precision, precision, recall, F1, calibration, and default rates by grade.
- Publishes a small browser-based results page in `docs/`.

## Run it

1. Follow `data/README.md` to download the loan sample.
2. Create an environment and install `requirements.txt`.
3. Run:

```bash
python src/train.py
```

4. Serve the repository locally and open `docs/`, or enable GitHub Pages from the `docs` folder.

## Important limitation

This is a historical sample from one lender and one year. It is a portfolio demonstration, not a production underwriting system, and it has not been validated for fairness, compliance, or performance across economic cycles.

