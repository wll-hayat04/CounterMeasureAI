# Source-code adaptation notes

The modules in `mcdm/` other than `article_method.py` were copied from the user's uploaded `talentrank-main.zip`.

The TalentRank tests passed in the supplied project (12 tests). The new article-specific method is intentionally separate because the paper's Fig. 7 uses column-sum normalization, while TalentRank's existing WSM uses max/min normalization.

The existing `weighting.ahp()` function is retained for later use with a genuine pairwise-comparison matrix. The article PDF does not publish the original matrix, so the final published weights are currently loaded directly from `data/criteria.json`.
