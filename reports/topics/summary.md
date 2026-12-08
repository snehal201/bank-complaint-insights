# Complaint topics: summary (Jan-Feb 2025, bank products)

## 1. Most complaints with text are mass-submitted templates
- 78,284 bank complaints with text; **47,444 (60.6%)** are near-duplicates of at least 5 other complaints (TF-IDF cosine > 0.5).
- Relief rate: templates **0.7%**, individual complaints **12.8%**.
- Templates by product: Money transfer, virtual currency, or money service 38,756, Checking or savings account 7,562, Credit card 764.
- Business meaning: template complaints take handling time but almost never lead to a remedy. Detecting them on arrival lets the team batch them and spend its time on individual cases.

## 2. What individual complaints are about (30,840 complaints, 16 topics)

| Topic | Complaints | Share | Relief rate | Monetary relief | Main product |
|---|---:|---:|---:|---:|---|
| Loan and mortgage payments: misapplied, late, escrow | 4,005 | 13.0% | 12.0% | 7.7% | Mortgage |
| Checks, deposits and funds held | 3,180 | 10.3% | 17.4% | 10.7% | Checking or savings account |
| Money sent to the wrong person / scam (Zelle) | 2,698 | 8.7% | 5.0% | 3.4% | Money transfer, virtual currency, or money service |
| Formal legal letters (foreclosure, disputes) | 2,295 | 7.4% | 12.4% | 7.1% | Checking or savings account |
| Credit card use, balance and charges | 2,276 | 7.4% | 28.7% | 18.8% | Credit card |
| Disputed or unauthorised transactions, fraud refunds | 2,206 | 7.2% | 22.6% | 19.3% | Checking or savings account |
| Student loan repayment, forbearance, forgiveness | 1,857 | 6.0% | 1.6% | 0.5% | Student loan |
| Cash App account and card problems | 1,804 | 5.8% | 1.1% | 0.9% | Money transfer, virtual currency, or money service |
| Wrong information on credit report | 1,694 | 5.5% | 16.4% | 2.1% | Credit card |
| Direct deposit / paycheck not credited | 1,682 | 5.5% | 3.6% | 2.3% | Checking or savings account |
| Account closed by the bank | 1,572 | 5.1% | 14.1% | 7.8% | Checking or savings account |
| Poor customer service | 1,552 | 5.0% | 18.0% | 12.0% | Checking or savings account |
| Can't reach the bank: phone, email, identity checks | 1,408 | 4.6% | 17.1% | 9.0% | Money transfer, virtual currency, or money service |
| Overdraft and account fees | 1,314 | 4.3% | 14.0% | 13.1% | Checking or savings account |
| Template-style: Zelle dispute handling (residual) | 898 | 2.9% | 0.3% | 0.2% | Money transfer, virtual currency, or money service |
| Template-style: Cash App 'unfair practices' (residual) | 399 | 1.3% | 3.0% | 2.0% | Money transfer, virtual currency, or money service |

Relief rate = share of complaints the company closed with monetary or non-monetary relief. Method: TF-IDF (1-2 grams, company names removed) + NMF, k = 16; topic = highest NMF weight.