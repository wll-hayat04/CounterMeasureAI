# CounterMeasureAI — Decision Intelligence Studio

## Installation sur le projet existant (Windows / CMD)

1. L'application actuelle reste ouverte dans un autre terminal ? Stopper le serveur avec `Ctrl + C`.
2. Dans `C:\Users\user\CounterMeasureAI`, renommer `app.py` en `app_previous.py`.
3. Copier **uniquement** les fichiers du ZIP dans `C:\Users\user\CounterMeasureAI` en conservant les dossiers :
   - `app.py` → racine du projet
   - `assets\studio.css` → dossier `assets`
   - `.streamlit\config.toml` → dossier `.streamlit`
   - `README_INSTALLATION.md` → racine (facultatif)
4. Démarrer :

```bat
cd C:\Users\user\CounterMeasureAI
.venv\Scripts\activate
python -m streamlit run app.py
```

5. Ouvrir `http://localhost:8501`. Si les anciennes couleurs persistent : `Ctrl + F5` dans le navigateur.

**Cette mise à jour est exclusivement visuelle et interactive.** Elle importe tes modules `experiment.py` et `llm_engine.py` existants. Elle ne modifie ni ton notebook ni tes données, fichiers JSON, poids AHP, scores Llama ou résultats d'analyse. Elle n'exige **aucune nouvelle bibliothèque** par rapport à `requirements.txt`.

### Fonctions

- **Vue d'ensemble** — bandeau premium, KPI, top 3, graphiques et synthèse.
- **Decision Lab** — ajustement interactif des cinq poids AHP, renormalisation automatique, recalcul instantané du classement, comparaison de scores et export CSV. **Ces simulations sont séparées des poids et du protocole publiés.**
- **Matrice MCDA** — heatmap, inspecteur des critères et contributions au score.
- **Robustesse** — 11 scénarios originaux et stress-test interactif sur un critère, score vs variation.
- **Analyse scientifique** — Spearman, concordance Top 3, tableau des rangs publiés.
- **Évaluations LLM** — audit des justifications V2 enregistrées, progression et évaluation optionnelle sur Ollama local.
- **Méthodologie** — équations, provenance et limites du protocole.

### Notes importantes

- Les alternatives **ex æquo gardent le même rang** même si les trois cartes sont présentées dans un ordre déterministe.
- **SC02 / SC03** ne sont pas revendiqués comme des reproductions : leurs données brutes originales ne sont pas disponibles.
- Le moteur affiche V2 comme jeu de classement uniquement si les **19** évaluations V2 sont complètes et valides. Les évaluations V2 partielles sont consultables dans l'onglet *Évaluations LLM*.
- Le bouton *Lancer cette évaluation* fait un véritable appel Ollama **uniquement lorsque tu cliques dessus**, et peut être lent sur CPU.
- L'application n'évalue **pas** la véracité factuelle des publications.

### Restaurer l'ancienne interface

Stopper Streamlit, renommer `app.py` (premium) en `app_premium.py` et remettre `app_previous.py` en `app.py`.
