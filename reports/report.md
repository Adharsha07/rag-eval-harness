# RAG eval report

## Config comparison

| Config | Hit@k | MRR | nDCG@k | Answer acc. | Abstain acc. | Overall |
|---|---|---|---|---|---|---|
| bm25-k1-c80-t0.4 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| bm25-k1-c80-t0.5 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| bm25-k1-c80-t0.6 | 0.95 | 0.95 | 0.95 | 0.77 | 0.75 | 0.77 |
| bm25-k3-c80-t0.4 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| bm25-k3-c80-t0.5 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| bm25-k3-c80-t0.6 | 0.95 | 0.95 | 0.95 | 0.77 | 0.75 | 0.77 |
| tfidf-k1-c80-t0.4 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| tfidf-k1-c80-t0.5 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| tfidf-k1-c80-t0.6 | 0.95 | 0.95 | 0.95 | 0.77 | 0.75 | 0.77 |
| tfidf-k3-c80-t0.4 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| tfidf-k3-c80-t0.5 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| tfidf-k3-c80-t0.6 | 0.95 | 0.95 | 0.95 | 0.77 | 0.75 | 0.77 |

## Failure breakdown for the best config (bm25-k1-c80-t0.4)

| Outcome | Count |
|---|---|
| correct | 18 |
| retrieval_miss | 1 |
| wrong_answer | 1 |
| false_abstain | 2 |
| correct_abstain | 3 |
| answered_unanswerable | 1 |

## Failing questions

- **q14** `false_abstain`: What is the minimum password length?
  - expected: 14 characters
  - got: (abstained)
  - retrieved: it-security
- **q15** `false_abstain`: Who do I call if my laptop is stolen?
  - expected: IT helpdesk
  - got: (abstained)
  - retrieved: it-security
- **q21** `retrieval_miss`: How long can I be off work after having a baby?
  - expected: 16 weeks
  - got: Paid time off, which most people call vacation, gives employees time to rest away from work.
  - retrieved: pto-policy
- **q22** `wrong_answer`: How often are work laptops replaced?
  - expected: every 3 years
  - got: Employees choose either a MacBook Pro or a ThinkPad as their work laptop.
  - retrieved: equipment
- **q24** `answered_unanswerable`: Does Northwind offer pet insurance?
  - expected: (abstain)
  - got: Northwind offers medical, dental, and vision insurance.
  - retrieved: benefits
