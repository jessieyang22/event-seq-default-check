# event-seq-default-check

A small test harness for the question an event foundation model has to answer at a lender. Does a representation learned from raw transaction histories, with no labels, add anything to the hand-built aggregate features that a tree model already uses for default prediction? And how big does that lift have to be before it is more than noise?

It runs end to end on a public bank dataset, cuts every account at its loan date, and reports each model with bootstrap intervals and a paired comparison against the tree baseline.

## Why this, and who it is for

[Lyon](https://lyon.so) (YC Fall 2026, San Francisco) builds private foundation models on enterprise event data for banks, fintechs, funds, brokers, and payments companies. Per its [YC page](https://www.ycombinator.com/companies/lyon), the models apply transformer methods to transaction histories, loan records, and customer activity, and feed embeddings into downstream credit, fraud, churn, and recommendation models. Lyon's site says training and inference run inside the customer's own cloud.

Two things decide whether that kind of model looks good in a bake-off against an incumbent tree model. The first is point-in-time discipline. One event dated after the decision is enough to make an embedding look brilliant. The second is sample size. Default labels are rare, so PR-AUC on a few hundred loans moves a lot between CV splits. This repo is a worked example of both on data anyone can download.

## Data

PKDD'99 Discovery Challenge "Berka" data from a Czech bank, 1993 to 1998. Downloaded at run time from a public GitHub mirror by `fetch_data.sh`. The data itself is not stored in this repo. The [CTU relational repository](https://relational.fel.cvut.cz/dataset/Financial) notes that ignoring the time order makes loan outcomes trivially separable, which is what the leak test below measures.

- <!--n:n_loans-->682 loans, <!--n:n_bad-->76 bad (status B, finished and unpaid, or D, running and in debt). Base rate 0.111.
- <!--n:n_events_pretrain-->919,458 pre-cutoff transactions across <!--n:n_accounts_pretrain-->4,500 accounts used for label-free pretraining.
- Loan accounts have <!--n:n_events_preloan_loan_accounts-->54,694 transactions before their loan date and <!--n:n_events_all_loan_accounts-->191,556 in total, so most of their history comes after the decision.

## What I built

1. `src/data.py` loads the files, sets labels, and applies the cutoff (only transactions strictly before the loan date).
2. `src/features.py` builds 22 hand features per loan. Balance level and minimum, negative balance count, sanction interest count, monthly inflow and outflow, a 90 day window, loan terms, payment to income, account age, and district salary and unemployment.
3. `src/events.py` and `src/encoder.py` turn each transaction into tokens (type, operation, purpose, amount decile, time gap, balance band) and pretrain a small GRU with next-event prediction on all 4,500 accounts' pre-cutoff histories. No loan labels are used. The loan embedding is the final and mean hidden state over the last 256 events before the loan.
4. A bag-of-events baseline (TF-IDF over event tokens and bigrams, then SVD to 32 dimensions), also label free.
5. `src/evaluate.py` runs 20 repeats of stratified 5-fold CV, averages out-of-fold scores, and bootstraps loans (2,000 resamples) for PR-AUC intervals and for the paired difference against the hand-feature GBM.
6. A temporal holdout that trains on loans granted before 1997 and tests on 1997 to 1998 (<!--n:temporal_test_n-->354 loans, <!--n:temporal_test_bad-->30 bad).
7. Two LEAKY variants that use every transaction, including those after the loan date, to show what a cutoff mistake looks like.

## Results

PR-AUC is the mean over 20 CV repeats. The interval is a 95% bootstrap over loans on the averaged out-of-fold scores. Top 10% capture is the share of bad loans in the riskiest tenth of scores. The difference column is the paired bootstrap mean against hand_gbm.

| model | PR-AUC | 95% CI | ROC-AUC | top 10% capture | diff vs hand_gbm | temporal PR-AUC |
|---|---|---|---|---|---|---|
| hand_gbm | 0.688 | 0.619 to 0.803 | 0.881 | 0.632 | base | 0.465 |
| hand_logit | 0.651 | 0.556 to 0.750 | 0.864 | 0.579 | -0.059 | 0.814 |
| gru_logit | 0.564 | 0.464 to 0.685 | 0.871 | 0.553 | -0.141 | 0.557 |
| tfidf_logit | 0.305 | 0.232 to 0.415 | 0.804 | 0.368 | -0.400 | 0.230 |
| hand+gru_logit | 0.662 | 0.579 to 0.766 | 0.904 | 0.539 | -0.043 | 0.757 |
| hand+gru_gbm | 0.712 | 0.648 to 0.820 | 0.908 | 0.618 | 0.022 | 0.548 |
| hand+tfidf_logit | 0.670 | 0.580 to 0.771 | 0.904 | 0.579 | -0.038 | 0.748 |
| LEAKY_hand_gbm | 0.988 | 0.961 to 1.000 | 0.993 | 0.908 | 0.269 | 1.000 |
| LEAKY_gru_logit | 0.742 | 0.657 to 0.835 | 0.940 | 0.671 | 0.033 | 0.703 |

What the data shows.

- **The label-free encoder learns real credit signal.** With no labels at all during pretraining, a logistic model on the GRU embedding alone reaches ROC-AUC 0.871, close to the hand-feature GBM at 0.881. On PR-AUC it trails more clearly, 0.564 vs 0.688, with a paired interval from -0.252 to -0.044. The plain bag-of-events baseline only gets 0.804, so the sequence model is picking up order and timing, not only event counts.
- **Adding the embedding to the tree model helps a little, and the interval is wide.** hand+gru_gbm has the best PR-AUC (0.712) and ROC-AUC (0.908). The paired lift over hand_gbm is 0.022 PR-AUC, with a 95% interval from -0.033 to 0.076. It beats the baseline in a 0.776 share of bootstrap resamples. With <!--n:n_bad-->76 bad loans that is suggestive, not proven.
- **The CV split alone moves PR-AUC by about 0.1.** Across the 20 repeats, hand_gbm ranges from 0.636 to 0.733. Any single-split comparison at this size can show a lift or a loss in either direction.
- **The temporal holdout reorders the models.** On 1997 to 1998 loans, hand_logit scores 0.814 and hand_gbm 0.465, the reverse of the CV ranking. Test bad rate is 0.085. Thirty positives is too few to trust either number on its own.
- **The cutoff is worth more than any model choice.** Feeding post-loan transactions into the same hand features lifts PR-AUC from 0.688 to 0.988. The leak comes from loan repayments and the balance path after origination. A test in `tests/` poisons every post-loan row and checks the features do not change.
- **One pre-loan rule is very sharp here.** <!--n:n_loans_neg_balance_preloan-->27 loans had a negative balance before the loan, and all <!--n:n_bad_neg_balance_preloan-->27 went bad. That is about a third of all bad loans caught with no false positives, which is why the hand features start from a high bar.

## How this could plug into an event-model eval

- Swap the GRU for any encoder that maps an account's pre-cutoff events to a vector. `embed()` is the only interface.
- Keep the cutoff function and the poison test as a gate before any comparison.
- Report the paired bootstrap difference and the spread across CV repeats next to the headline lift. On a book with tens of millions of accounts the intervals shrink a lot, which is where a sequence model has room to separate from the trees.

## How to run

```
./fetch_data.sh
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas scikit-learn torch pytest
.venv/bin/python run.py                 # about 90 seconds on a laptop CPU
.venv/bin/python -m pytest -q
.venv/bin/python check_readme.py        # fails if README numbers differ from results/
```

Outputs go to `results/`. Only the aggregate files (`metrics.json`, `results_table.csv`) are committed. The per-account files (`oof_scores.csv`, `hand_features_preloan.csv`) are written locally and ignored, since they are derived row by row from the bank data.

## Limits

- One small, old dataset from one bank. 76 positives is the main constraint on every number above.
- The encoder is tiny (one GRU layer, 4 epochs, under a million events). It is a stand-in for the interface, not a claim about what a large event model can do.
- Pretraining uses the 682 loan accounts' pre-cutoff histories without labels, alongside the other accounts. Non-loan accounts keep their full history, which can extend past other accounts' loan dates. Neither exposes any loan outcome.
- Hyperparameters were set once and not tuned, to keep the comparison fair.
