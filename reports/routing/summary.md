# Routing classifier

- Task: predict the handling team from the complaint text (10 products grouped into 6 teams).
- Data: individual bank complaints, Jan-Feb 2025. Train: 23,891 received before 2025-02-10; test: 6,949 received from 2025-02-10 on.

## Model comparison (test set)
| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline: always the biggest team | 27.5% | 0.072 |
| TF-IDF + logistic regression | 83.1% | 0.847 |
| TF-IDF + linear SVM | 83.7% | 0.851 |

Chosen model: **TF-IDF + logistic regression**.

## Per team (chosen model)
| Team | Precision | Recall | F1 | Test complaints |
|---|---:|---:|---:|---:|
| Accounts | 79.0% | 80.9% | 0.799 | 1,912 |
| Cards | 85.1% | 84.5% | 0.848 | 1,940 |
| Consumer lending | 81.2% | 87.2% | 0.841 | 810 |
| Mortgages | 94.9% | 90.6% | 0.927 | 671 |
| Payments & transfers | 73.6% | 72.4% | 0.730 | 1,026 |
| Student loans | 97.6% | 90.0% | 0.937 | 590 |

Confusion matrix: `reports/routing/confusion_matrix.png`.

Biggest mix-up: 20% of **Payments & transfers** complaints are sent to **Accounts**. These are often genuinely ambiguous (for example a Zelle payment made from a checking account), so a shared queue or a clear routing rule for them is worth more than a better model.

## How much routing can be automated
Route automatically only when the model is confident enough; everything else goes to a person.

| Confidence at least | Auto-routed | Accuracy of auto-routed | Sent to a person |
|---:|---:|---:|---:|
| 0.5 | 90.7% | 87.0% | 9.3% |
| 0.6 | 82.7% | 89.6% | 17.3% |
| 0.7 | 74.2% | 92.0% | 25.8% |
| 0.8 | 64.0% | 94.3% | 36.0% |
| 0.9 | 49.8% | 96.6% | 50.2% |

## Template complaints (not used in training)
On 1,940 template complaints from the test period, the model picks the right team 96.6% of the time.