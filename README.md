# Reserving Investigator

Démonstrateur d'analyse de triangles de réserves : un moteur actuariel déterministe produit les indicateurs, et un agent choisit les vérifications puis rédige une conclusion appuyée par des preuves.

La documentation de référence est en **MDX** : [Architecture, démarche de l'agent, méthode et limites](docs/README.mdx).

## Lancer l'interface

Python 3.11 ou supérieur :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.web
```

Ouvrir `http://127.0.0.1:8000`. Le mode heuristique local fonctionne sans clé API. La configuration d'un fournisseur LLM et les limites du mode de secours sont décrites dans la [documentation MDX](docs/README.mdx#configuration-du-modèle).

## Lancer une analyse en terminal

```powershell
python -m src.cli list --negative --limit 10
python -m src.cli run "State Farm Mut Grp | ppauto" --client heuristic
```

Les données utilisées proviennent du CAS Loss Reserving Database (CLRD). Les montants sont exprimés en milliers de dollars ; le taux de frais par défaut est une hypothèse de scénario. Voir la documentation pour la définition des indicateurs, l'interprétation du backtest, la boucle de l'agent et les limites de l'analyse.

## Licence

MIT. Voir [LICENSE](LICENSE).
