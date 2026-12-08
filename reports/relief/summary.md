# Relief risk: which complaints end with the customer getting relief?

- Data: 30,619 individual bank complaints with a final outcome, Jan-Feb 2025. Relief rate 12.8%.
- Train: 23,722 received before 2025-02-10; test: 6,897 after.
- Company is not a feature, and bank and app names are masked in the text (a first version picked up nicknames like "bofa" and "citi"), so the model learns which problems lead to relief, not which banks pay.
- Relief was more common in the test weeks than in training (11.8% vs. 16.3%).

## Model comparison (test set)
Random guessing gives ROC AUC 0.5 and PR AUC 0.163 (the relief rate).

| Model | ROC AUC | PR AUC |
|---|---:|---:|
| Product + issue only (logistic regression) | 0.721 | 0.313 |
| Text + product + issue (Logistic regression) | 0.744 | 0.344 |
| Text + product + issue (XGBoost) | 0.727 | 0.331 |

## Using the score to order the queue (Logistic regression)
| Review first | Relief rate in that group | Lift vs. random | Share of all relief cases caught |
|---:|---:|---:|---:|
| top 10% | 41.9% | 2.6x | 25.7% |
| top 20% | 35.0% | 2.1x | 42.9% |
| top 30% | 31.8% | 2.0x | 58.5% |

## Words that push towards relief (logistic regression)
atm, returned, bonus, credit, opened, online, check, hours, dollars tried, fee, refund, requested, glitch, hold, reversed, negative balance, claim, checked, manage, promotion

## Words that push away from relief
direct deposit, issues, thursday, scammed, paying, timely, technical, receive, restriction, double, instructions, conditions, charged account, live, outage, lawsuit, reply, direct, mortgage, payments

## Relief rate by issue (issues with at least 150 complaints)
| Issue | Complaints | Relief rate |
|---|---:|---:|
| Problem with a purchase shown on your statement | 1,620 | 38.5% |
| Fees or interest | 949 | 35.9% |
| Advertising and marketing, including promotional offers | 323 | 29.7% |
| Getting a credit card | 703 | 29.3% |
| Trouble using the card | 326 | 29.1% |
| Other features, terms, or problems | 844 | 27.5% |
| Problem when making payments | 483 | 22.4% |
| Problem with a company's investigation into an existing problem | 269 | 17.8% |
| Closing your account | 557 | 17.8% |
| Closing an account | 1,012 | 17.7% |
| Trouble accessing funds in your mobile or digital wallet | 299 | 16.4% |
| Problem with a lender or other company charging your account | 959 | 16.0% |
| Trouble using your card | 271 | 15.9% |
| Incorrect information on your report | 519 | 15.2% |
| Opening an account | 516 | 14.7% |
| Problems at the end of the loan or lease | 225 | 12.9% |
| Managing an account | 5,490 | 12.6% |
| Problem caused by your funds being low | 1,383 | 12.4% |
| Improper use of your report | 164 | 10.4% |
| Managing the loan or lease | 522 | 10.0% |
| Money was not available when promised | 305 | 9.2% |
| Problem with a purchase or transfer | 186 | 8.6% |
| Charged fees or interest you didn't expect | 318 | 8.5% |
| Repossession | 516 | 7.6% |
| Getting a loan or lease | 281 | 6.4% |
| Unexpected or other fees | 200 | 5.5% |
| Managing, opening, or closing your mobile wallet account | 151 | 5.3% |
| Fraud or scam | 1,831 | 4.6% |
| Struggling to pay your loan | 225 | 4.4% |
| Trouble during payment process | 1,365 | 4.4% |
| Other service problem | 189 | 4.2% |
| Unauthorized transactions or other transaction problem | 984 | 3.8% |
| Closing on a mortgage | 169 | 3.6% |
| Applying for a mortgage or refinancing an existing mortgage | 201 | 3.5% |
| Other transaction problem | 2,642 | 2.8% |
| Struggling to pay mortgage | 481 | 2.5% |
| Struggling to repay your loan | 403 | 1.7% |
| Confusing or missing disclosures | 522 | 1.3% |
| Dealing with your lender or servicer | 1,114 | 0.8% |