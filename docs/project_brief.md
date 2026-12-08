# Project Brief: Bank Complaint Insights

## Situation
A retail bank's customer service team receives thousands of complaints a month. Each one is read by hand, sent to a team, and answered within a deadline. The team does not know which problems drive the most complaints, which ones end in compensation, or whether things are getting better or worse.

The client in this project is fictional. The data is real: public complaints about US banks from the CFPB Consumer Complaint Database.

## Business questions
1. **What are customers complaining about?** Group the complaint texts into clear topics, below the CFPB's own "issue" labels.
2. **Which problems cost the most?** Which topics most often end in monetary or other relief for the customer?
3. **Can routing be automated?** Can a model read a complaint and send it to the right team, accurately enough to save manual work?
4. **What should the bank fix first?** Three priorities, each with the evidence and a suggested action.

## Stakeholders
| Role | What they need |
|---|---|
| Head of Customer Service (sponsor) | Top problems, trends, and where to act first |
| Complaint handling team | Faster, correct routing; fewer cases sent to the wrong team |
| Product owners (accounts, cards, loans) | Root causes for their own product |
| Compliance | Response deadlines met; early warning on topics regulators watch |

## Scope
- **In:** complaints about bank products (accounts, cards, money transfers, mortgages, consumer loans) received since 01/2023.
- **Out:** credit bureau and debt collection complaints (mostly about bureaus and collectors, not banks); any real-time system.

## Deliverables
| # | Deliverable | Audience |
|---|---|---|
| 1 | Data analysis report (volumes, products, issues, responses) | Project team |
| 2 | Topic model of complaint texts, with readable topic names | Product owners |
| 3 | Routing classifier with accuracy per team and a confusion analysis | Complaint team |
| 4 | Relief-risk analysis: which topics end in compensation | Head of Customer Service, Compliance |
| 5 | Power BI dashboard | All |
| 6 | Streamlit demo: paste a complaint, get team, topic and relief risk | Complaint team |
| 7 | Management deck (8-10 slides, German and English) with 3 recommendations | Sponsor |
| 8 | 5-minute recorded presentation | Sponsor |

## Success measures
- Routing model beats a simple baseline (most frequent class and TF-IDF + logistic regression), reported with macro F1 per team.
- Every topic has a plain-language name that a product owner agrees describes it.
- Each recommendation is backed by numbers from the data and states the expected effect.

## Limits to state openly
- Complaint counts are not adjusted for bank size; the data has no customer counts, so this project does not rank banks against each other.
- Only complaints whose authors agreed to publish them have a text narrative.
- US data and US products; the methods carry over to a German bank, but the findings do not.
