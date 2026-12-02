# Phase 2 descriptive EDA

All figures are descriptive and source-separated. Amounts use USD in the acquired U.S. sources and in Track C; D01 amounts are reimbursements, not submitted charges. D07 and D08 are independently licensed synthetic samples; Track C is a controlled simulation. No industry prevalence or model-performance claim is made.

- D01 EDA sample rows: 80,000; provider labels: 506 positive of 5,410 labeled providers.
- D07 claim rows: 65,190; positive sample labels: 1,513; phantom positive labels: 0.
- D08 medical lines: 12,845; statistically assigned positive sample labels: 647.
- Track C main lines: 122,007; distinct providers: 500; distinct patient complexities: 6.
- Track C provider-patient graph edges: 49,460; provider nodes: 500; patient nodes: 9,911.
- Track C documentation status counts: {"delayed": 23878, "missing": 13717, "observed": 84412}.

Figures: `figures/amount_distributions.png`, `figures/label_distributions.png`, `figures/monthly_claim_lines.png`, `figures/utilization_and_complexity.png`, and `figures/graph_and_flag_summaries.png`.
