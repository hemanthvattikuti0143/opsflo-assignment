# Assumptions, trade-offs, production improvements
## Assumptions
- Missing a failure costs more than a false alarm, so recall matters and classes are weighted.
## Trade-offs
- Random Forest over Logistic Regression: much better precision, less interpretable.
## Production improvements
- Tune the decision threshold to downtime costs, validate on real sensor data, monitor drift.
