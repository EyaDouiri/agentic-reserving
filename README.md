# Reserving Investigator

Un agent d'investigation actuarielle qui explique pourquoi le résultat technique
d'un portefeuille d'assurance non-vie est négatif.

Le projet sépare strictement le calcul et l'interprétation :

- un **moteur actuariel déterministe** calcule primes, ultimes chain-ladder,
  décomposition par année et par délai, diagnostic de développement,
  comparaison de marché et backtesting ;
- un **agent** appelle six outils, lit leurs sorties et rédige une conclusion
  structurée. Il ne calcule aucun chiffre et ne cite que des `evidence_id`
  réellement produits ;
- un **vérificateur** contrôle après coup que chaque nombre de la conclusion
  figure dans une sortie d'outil, avec une tolérance d'arrondi de 1 %.

## Démarrage rapide

Prérequis : Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.web
```

Sans configuration externe, l'application utilise le mode local déterministe.
Pour activer OpenRouter avec un modèle gratuit et le *tool calling* natif, copie `.env.example`
vers `.env`, puis renseigne ta clé et le nom d'un modèle disponible :

```bash
Copy-Item .env.example .env
# Modifie ensuite .env localement : LLM_API_KEY
python -m src.web
```

Le fichier `.env` est ignoré par Git. Après l'avoir modifié, redémarre le
serveur pour charger la configuration. Si le fournisseur externe renvoie une
erreur (par exemple une limite 429), l'interface relance l'investigation en
mode déterministe local et identifie clairement ce mode de secours.

Autres commandes :

```bash
python -m src.cli list --lob medmal --limit 10
python -m src.cli list --negative --min-premium 100000 --limit 20
python -m src.cli run "Otsego Mut Fire Ins Co | othliab" --json --no-trace
python eval/run_eval.py --no-trace
```

## Interface web

Une interface locale complète accompagne la CLI : sélection d'un portefeuille,
conversation de suivi avec l'analyste, étapes de vérification et preuves
inspectables, conclusion structurée, catalogue des 775 portefeuilles, résultats
d'évaluation et page méthode.

```bash
python -m src.web
```

L'application écoute par défaut sur `http://127.0.0.1:8000` et ouvre le
navigateur. Options utiles :

```bash
python -m src.web --no-open --port 8000     # sans ouverture automatique
python -m src.web --build-catalog           # recalcule .cache/portfolio_catalog.json
```

Le catalogue des KPI est pré-calculé une fois dans
`.cache/portfolio_catalog.json` (775 portefeuilles, quelques dizaines de
secondes). Sans ce cache, l'API reste utilisable et le calcul démarre en
arrière-plan. Le backend FastAPI expose des jobs asynchrones que le navigateur
interroge pour afficher la trace au fil de l'eau ; les chiffres continuent de
venir exclusivement des outils déterministes.

## Exemple de conclusion

Sur `State Farm Mut Grp | ppauto`, l'agent constate un résultat technique de
`-4 143 809,36 k USD`, un loss ratio de `0,7852` et un combined ratio de
`1,0352`. Avec l'hypothèse de frais de 25 %, le modèle signale une perte malgré
un loss ratio inférieur à 1. Cela rend l'hypothèse de frais déterminante dans
ce scénario, sans établir que les frais réels expliquent la perte.

## Architecture

```text
src/
  data.py              chargement CAS CLRD, triangles, sélection de portefeuille
  engine/
    reserving.py       facteurs, ultimes, émergence, diagnostic, backtesting
    kpis.py            résultat technique, ratios, comparaison de périodes
    drilldown.py       décomposition par année et par délai
    benchmark.py       comparaison à la branche (médiane, quartiles)
  tools.py             6 outils JSON + evidence_id + validation de conclusion
  llm.py               interface LLM, client OpenAI-compatible, client heuristique
  agent.py             boucle bornée, garde-fous, trace rich et JSON
  verifier.py          contrôle anti-hallucination post-hoc
  cli.py               interface en ligne de commande
  catalog.py           catalogue pré-calculé des 775 portefeuilles
  web.py               API FastAPI, jobs asynchrones, pages statiques
  web_static/          interface web sans étape de build
eval/
  run_eval.py          banc d'essai sur 10 portefeuilles négatifs
  results/             résultats réels générés
tests/                 73 tests unitaires et d'intégration
docs/README.mdx        documentation détaillée en 12 sections
```

## Outils exposés

| Outil | Réponse |
|---|---|
| `get_kpis` | primes, ultimes, frais, résultat technique, loss ratio, combined ratio |
| `drill_down` | contributions par année de survenance ou par délai de développement |
| `compare_to_market` | position face aux quartiles de la même branche |
| `compare_periods` | évolution entre deux années de survenance |
| `development_analysis` | niveau initial vs développement tardif défavorable |
| `run_backtest` | projection sur triangle tronqué vs ultimes observés |

Chaque sortie contient les chiffres bruts, un résumé lisible et un
`evidence_id` unique. Les erreurs sont renvoyées comme observations et ne
créent pas de preuve.

## Boucle agent

```text
hypothèse -> outil -> observation -> hypothèse -> ... -> submit_conclusion
```

- 8 itérations maximum par défaut ;
- arrêt uniquement avec une conclusion valide citant au moins 2 `evidence_id` ;
- détection des appels répétés ;
- erreurs d'outil récupérables ;
- délais séparés pour le LLM, les outils et l'investigation ;
- trace complète en JSON et rendu `rich` dans le terminal.

## Évaluation

Le banc d'essai couvre 10 portefeuilles à résultat négatif, dont 3 avec
développement tardif défavorable. La vérité terrain est calculée par le moteur :
années principales, direction du développement, position de marché.

Résultat du run de référence (`eval/results/eval_report.md`, client heuristique
déterministe) :

- 10/10 conclusions entièrement correctes et sourcées ;
- 10/10 années principales citées ;
- 10/10 couples des deux années principales cités ;
- 10/10 directions de développement correctes ;
- 10/10 positions de marché correctes ;
- 100 % des nombres sourcés, aucun nombre non sourcé ;
- 7,5 itérations en moyenne.

Ces chiffres valident la traçabilité et l'orientation des explications pour une
politique déterministe. Ils ne mesurent pas la qualité de raisonnement d'un LLM :
le même protocole s'exécute avec `--client llm` lorsqu'une clé est disponible.

## Limites

- Le taux de frais de 25 % est une hypothèse explicite, pas une donnée CAS.
- Les ultimes sont des projections chain-ladder simples, sans intervalle de
  confiance ; le repli sur l'encouru est signalé.
- Les petits portefeuilles peuvent produire des facteurs instables ; les trois
  cas de développement tardif de l'évaluation sont de très petits triangles.
- La base ne contient ni sinistres individuels, ni inflation, ni changement de
  mix, ni données de marché externes.
- L'évaluation note la présence et l'orientation des causes, pas la finesse
  causale de la rédaction.

## Documentation

La méthode détaillée, la boucle d'investigation, l'interprétation du backtest,
la configuration OpenRouter et les limites sont décrites dans [docs/README.mdx](docs/README.mdx).

## Tests

```bash
python -m pytest -q
```

La suite couvre le chargement des données, les facteurs et ultimes, l'émergence,
le diagnostic de développement, le backtesting, les identités de KPI, les
décompositions, le benchmark, les outils, la boucle agent, le vérificateur,
l'évaluation, la CLI et l'interface web.

## Licence

MIT. Voir `LICENSE`.
