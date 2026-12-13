# Fine-tuning comparison

Finished 76 of 76 scheduled flights.
Recommended checkpoint is the baseline model.

| Model | Cases | Flights | Survival | Completion | IAS RMS (m/s) | Cross-track RMS (m) | Altitude RMS (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | ordinary | 8 | 100.0% | 100.0% | 0.70 | 10.84 | 1.59 |
| baseline | unseen compositions | 8 | 100.0% | 100.0% | 0.89 | 10.97 | 1.85 |
| baseline | long | 8 | 100.0% | 100.0% | 0.70 | 8.94 | 1.26 |
| baseline | acquisition | 8 | 62.5% | 62.5% | 1.27 | 88.81 | 4.99 |
| baseline | retention | 6 | 83.3% | — | — | — | — |
| fine tuned | ordinary | 8 | 100.0% | 100.0% | 0.57 | 11.19 | 1.36 |
| fine tuned | unseen compositions | 8 | 100.0% | 100.0% | 0.82 | 14.91 | 1.72 |
| fine tuned | long | 8 | 100.0% | 100.0% | 0.66 | 10.03 | 1.28 |
| fine tuned | acquisition | 8 | 62.5% | 62.5% | 0.74 | 80.30 | 4.10 |
| fine tuned | retention | 6 | 83.3% | — | — | — | — |

## Decision checks

- Retention passed.
- Ordinary passed.
- Unseen compositions failed.
- Long failed.
- Acquisition passed.
- Mean cross track improvement failed.
