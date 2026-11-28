# CounterMeasureAI — Synthèse de l'expérimentation

**Reproduction méthodologique** de Noronha et al. (2026), *Automating the process of selecting countermeasures through multi-criteria decision analysis with large language models*, *Discover Artificial Intelligence* 6:260. DOI : https://doi.org/10.1007/s44163-026-00910-3

## Objectif

Construire un système d'aide à la décision qui recommande trois contre-mesures contre une publication potentiellement trompeuse, en associant des scores produits par un LLM à une agrégation MCDA utilisant les poids AHP publiés.

## Données et hypothèses

- **Alternatives :** 19 contre-mesures (Tableau 5).
- **Critères :** C1 confiance dans les médias (0,286), C2 éducation aux médias (0,202), C3 consensus des fact-checkers (0,205), C4 stabilité sociale et économique (0,123), C5 ressources policières (0,184).
- **Scénario principal :** SC01, exemple de tweet NHS/COVID-19 cité dans l'article. Le tweet n'est pas supposé factuellement faux sans vérification indépendante.
- **Scores expérimentaux :** Llama 3.1 8B exécuté localement avec Ollama. Les scores ne sont pas les valeurs publiées par les auteurs.
- **AHP :** seuls les poids normalisés de l'article sont connus, pas les matrices de comparaison expertes originales; aucune reconstruction spéculative de ces matrices n'est tentée.

## Méthodologie

Pour la matrice de performances `X` (19 × 5), normalisation par somme de colonne :

`r_ij = x_ij / sum_k(x_kj)` ; puis `S_i = sum_j(w_j*r_ij)`.

Les alternatives sont classées par `S_i` décroissant. Les ex æquo sont **conservés** dans leurs rangs affichés, alors que l'affichage des trois recommandations sélectionne trois lignes en ordre déterministe.

**Robustesse :** 11 scénarios : poids initiaux et variation relative de ±6 % de chacun des cinq poids, avec rééquilibrage proportionnel des quatre autres. Pour chaque alternative, `Mean Rank`, écart-type de population `Rank SD` et `RI = 1 - SD/8.98`.

## Résultats V1 (à partir des scores Llama communiqués)

- **Top 3 :** CM13 (planification stratégique), CM16 (fact-checking), CM19 (sensibilisation et éducation aux médias), **tous ex æquo** au rang 1, score global ≈ 0,065342.
- **Diversité des évaluations :** six vecteurs distincts pour 19 contre-mesures. Dix-sept contre-mesures (89,47 %) partagent leurs scores avec une autre alternative.
- **Sensibilité :** aucun rang ne change sur les 11 jeux de poids; écart-type de rang moyen 0; RI moyen 1.
- **Comparaison au Tableau 4 :** Spearman ρ ≈ 0,1138, soit une association positive très faible des rangs moyens. Intersection Top 3 = {CM16, CM19}.

**Interprétation :** la stabilité de rang ne signifie pas nécessairement une forte qualité des évaluations. Les nombreuses égalités expliquent en partie la faible discrimination entre mesures. La comparaison avec le Tableau 4 est *descriptive* car il ne fournit pas les mêmes scores bruts ni nécessairement la même expérience.

## Expérience V2

Protocole d'évaluation individualisée par mesure, produisant cinq scores 1–10 et cinq justifications en JSON valide, sauvegardés mesure par mesure. Les premiers résultats sauvegardés pour CM16 et CM03 sont identiques `[8, 7, 9, 6, 8]`, ce qui souligne que l'ajout de justifications ne garantit pas automatiquement la diversité des scores.

Les 17 sorties restantes doivent être **effectivement calculées** par Ollama pour établir un classement V2 complet. Le prototype Streamlit fonctionne en attendant avec les données V1; il distingue explicitement les données V2 partielles.

## Limites scientifiques

1. Une publication soupçonnée d'être trompeuse ne peut être déclarée fausse sans preuve externe.
2. Les scores locaux sont des évaluations de modèle, non des observations d'experts.
3. Le modèle LLM peut générer des justifications plausibles mais insuffisamment ancrées dans des faits vérifiés.
4. Le Tableau 4 contient des rangs moyens sur 11 scénarios, et non des scores LLM bruts.
5. L'article ne fournit pas toutes les entrées des scénarios SC02/SC03, ni toutes les données originales requises pour une reproduction numérique parfaite.

## Démonstration

`python -m streamlit run app.py` affiche le Top 3, la matrice 19×5, les critères et poids, l'analyse de sensibilité, la comparaison avec l'article et les justifications V2 disponibles. `python run_all.py` complète progressivement les scores V2 avec l'Ollama local, et reprend les calculs après interruption sans réévaluer les mesures déjà enregistrées.
