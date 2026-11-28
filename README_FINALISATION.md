# CounterMeasureAI — finalisation accélérée

Projet exécutable pour reproduire **la méthode** de Noronha et al. (2026) sur SC01 : 19 alternatives, 5 critères, normalisation par somme des colonnes, pondération AHP publiée, classement, robustesse ±6 %, comparaison descriptive avec le Tableau 4 et traçabilité des justifications LLM.

## Option 1 — Projet existant, Windows (recommandé)

1. Fais une **copie de sauvegarde** de ton dossier `C:\Users\user\CounterMeasureAI`.
2. Décompresse `CounterMeasureAI_ajouts.zip` à la **racine de ton projet existant** (`CounterMeasureAI`). Il ajoute `app.py`, `experiment.py`, `llm_engine.py`, `run_all.py`, un CSV V1 de secours, ainsi que ce README; il ne remplace pas tes modules MCDA, ton notebook ou tes JSON déjà sauvegardés.
3. Ouvre **CMD** ou le terminal VS Code à la racine de ton projet :

```bat
cd C:\Users\user\CounterMeasureAI
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

4. Ouvre l'adresse locale indiquée, généralement `http://localhost:8501`.
5. Dans l'app, choisis les scores V1 : **la démonstration fonctionne même si V2 est incomplète**.

## Reprendre les 17 évaluations V2

Avec Ollama ouvert et `llama3.1:8b` installé, dans **un autre terminal CMD** :

```bat
cd C:\Users\user\CounterMeasureAI
.venv\Scripts\activate
python run_all.py
```

- Les fichiers `SC01_v2_CM03.json` et `SC01_v2_CM16.json` déjà présents sont ignorés.
- Chaque JSON est sauvegardé immédiatement après validation.
- Si tu interromps le programme, relancer `python run_all.py` reprend ce qui manque.
- Pour ne traiter que 3 contre-mesures par exécution : `python run_all.py --limit 3`.
- Si tu utilises seulement le CPU, les 17 appels peuvent prendre beaucoup de temps. **Tu n'es pas obligée de les finir pour présenter le prototype V1 aujourd'hui.**
- Quand les 19 JSON sont prêts, l'application active automatiquement la sélection des scores V2.
- Le script exporte aussi automatiquement les CSV de robustesse V2.

## Important — état des données

La version complète du projet contient `SC01_v1_reconstructed_from_chat.csv` : ce CSV recopie **les scores Llama V1 que tu as transmis pendant la séance**, ce n'est pas une matrice originale de l'article. L'app cherche **en priorité** ton fichier expérimental `SC01_llama3.1_8b.csv` si tu l'as conservé.

Le prototype peut fonctionner immédiatement sur SC01. Les cas SC02 et SC03 sont identifiés dans l'interface, mais les cas originaux complets **ne sont pas publiés dans la source** : ils ne sont pas fabriqués ni présentés comme reproduits.

## Livrable à montrer

- Notebook `01_data_exploration.ipynb`: données, V1, sensibilité et comparaison avec le Tableau 4.
- App Streamlit : Top 3, matrice de décision, poids, robustesse 11 scénarios, Spearman et justifications V2 sauvegardées.
- Source : Noronha et al. (2026), DOI `10.1007/s44163-026-00910-3`.

## Tests rapides

```bat
python -m pytest -q
python -m py_compile app.py experiment.py llm_engine.py run_all.py
```
