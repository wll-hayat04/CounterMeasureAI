# CounterMeasure AI — research reproduction starter

This starter project adapts selected, tested modules from the uploaded TalentRank project to the paper:

Noronha, E., Varela da Costa, J., & Mira da Silva, M. (2026).
*Automating the process of selecting countermeasures through multi-criteria decision analysis with large language models*.
Discover Artificial Intelligence, 6, 260.
https://doi.org/10.1007/s44163-026-00910-3

## What is included

- `data/criteria.json`: the five criteria and published normalized weights (Table 3, p. 13).
- `data/countermeasures.json`: the 19 countermeasures (Table 5, p. 14).
- `data/scenarios.json`: the three scenario categories described in Section 5.1 and the NHS tweet example shown in Fig. 6, p. 12.
- `data/reference_results.json`: the mean ranks and rank standard deviations reported in Table 4, plus the published robustness and expert-evaluation indicators.
- `mcdm/weighting.py`, `ranking.py`, `analysis.py`, `fuzzy.py`: reusable modules copied from the supplied TalentRank project.
- `mcdm/article_method.py`: a separate implementation of the article's ranking calculation shown in Fig. 7, p. 14.
- `tests/test_article_method.py`: tests for the article-specific calculation.

## Important methodological notes

1. The paper obtains criterion weights from expert pairwise comparisons aggregated using the geometric mean. The PDF publishes the final normalized weights, but not the underlying pairwise-comparison matrices. This starter therefore uses the published weights as reference inputs; it does **not** fabricate an AHP comparison matrix.
2. The article's Fig. 7 explicitly normalizes the score matrix column-wise by dividing each value by the sum of its criterion column. This differs from the existing TalentRank `mcdm.ranking.wsm` normalization. Use `mcdm.article_method.weighted_sum_ranking` for the article reproduction.
3. The paper describes three scenario categories: COVID-19-related, far-left political, and far-right political disinformation. The PDF includes a concrete NHS-related tweet example for the COVID-19 scenario, but does not provide full raw case payloads for all three scenarios.
4. Table 4 reports **mean ranks and rank standard deviations** from the paper's sensitivity analysis. These are not the original LLM score matrix and should not be treated as a per-case ranking.
5. No original LLM score matrix is included in this starter. Any later demo scores must be clearly labelled as illustrative, and any newly generated LLM evaluations must be stored separately from published reference results.

## Run tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Next development steps

1. Build a validated JSON schema for LLM evaluations: one score (1–10) and one evidence-based justification for each countermeasure–criterion pair.
2. Add an LLM adapter based on the existing TalentRank `llm.py`, replacing CV scoring with countermeasure performance elicitation.
3. Add the Streamlit interface after the article-specific decision engine and data validation are tested.
