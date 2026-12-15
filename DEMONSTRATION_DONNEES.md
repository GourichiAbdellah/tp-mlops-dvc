# Versionnement du dataset avec un pointeur .dvc

Git conserve data/raw/breast_cancer.csv.dvc ; le CSV est ignore par Git et ses
versions sont sauvegardees par DVC sur Azure Blob Storage. Les scripts Python
lisent le CSV reel. Dans dvc.yaml, la dependance CSV permet a DVC de detecter les
changements de son contenu. Le pointeur .dvc, suivi dans Git, designe cette donnee.

Les tags v1.0 et v2.0 existants sont conserves. Deux tags supplementaires servent a
isoler la demonstration du versionnement des donnees, a modele constant :

| Tag | Nombre de lignes | C | Pointeur du dataset dans Git |
| --- | ---: | ---: | --- |
| data-v1 | 569 | 1.0 | data/raw/breast_cancer.csv.dvc |
| data-v2 | 500 | 1.0 | data/raw/breast_cancer.csv.dvc |

Le ZIP contient dvc.yaml, trois scripts dans src et cette notice. Le script
src/evaluate.py, params.yaml, la configuration Azure et le hook Git deja installe
restent ceux du projet existant. Le dataset devient une entree externe du
pipeline, geree par dvc add. L'etape extract lit cette entree et produit un fichier
intermediaire ; preprocess et train conservent leurs roles precedents.

## 1. Installer et suivre les 569 lignes par un fichier .dvc

Telecharger le ZIP dans C:\Users\abdel\tp-mlops-dvc, puis executer les commandes
depuis ce dossier. Les blocs suivants supposent que chaque commande a reussi.

```powershell
git switch master
@(Import-Csv .\data\raw\breast_cancer.csv).Count
Expand-Archive .\TP_MLOps_DVC_Version_Donnees.zip -DestinationPath . -Force
.\.venv\Scripts\dvc.exe add data/raw/breast_cancer.csv
.\.venv\Scripts\dvc.exe repro
Get-Content .\data\raw\breast_cancer.csv.dvc
```

Le comptage doit donner 569. Le nouveau dvc.yaml supprime le CSV des sorties
generees par extract : il ne peut pas etre gere simultanement comme sortie de
cette etape et comme entree suivie par un .dvc independant.

```powershell
git add -- src/prepare.py src/train.py src/create_dataset.py dvc.yaml dvc.lock data/raw/breast_cancer.csv.dvc data/raw/.gitignore data/extracted/.gitignore DEMONSTRATION_DONNEES.md
git ls-files -- "*.csv" "*.joblib" ".dvc/config.local"
git commit -m "Track the 569-row dataset with a DVC pointer"
git tag data-v1
.\.venv\Scripts\dvc.exe push --all-tags
```

git ls-files doit rester sans resultat pour les CSV, modeles et secrets.

## 2. Creer et enregistrer le dataset de 500 lignes

```powershell
.\.venv\Scripts\python.exe src/create_dataset.py --rows 500
.\.venv\Scripts\dvc.exe add data/raw/breast_cancer.csv
.\.venv\Scripts\dvc.exe repro
@(Import-Csv .\data\raw\breast_cancer.csv).Count
.\.venv\Scripts\dvc.exe diff data-v1
git diff -- data/raw/breast_cancer.csv.dvc
.\.venv\Scripts\dvc.exe metrics show
```

Attendu : 500 lignes, un pointeur .dvc modifie et les trois etapes du pipeline
relancees parce que les donnees d'entree ont change. Les 500 observations forment
un sous-ensemble reproductible des 569 observations originales, sans modification
de leurs valeurs ni de leurs colonnes. C reste a 1.0 et le decoupage reste a 20 %
pour le test. Les jeux de test changent entre ces deux versions : une difference
de metriques seule ne prouve donc pas une amelioration du modele.

Une seconde execution sans changement doit ignorer les etapes :

```powershell
.\.venv\Scripts\dvc.exe repro
git add -- data/raw/breast_cancer.csv.dvc dvc.lock
git commit -m "Version the dataset with 500 observations"
git tag data-v2
.\.venv\Scripts\dvc.exe push --all-tags
```

## 3. Prouver la restauration automatique des donnees

Le hook post-checkout deja installe lance dvc pull lors du changement de version.
Ne pas relancer le pipeline ni taper dvc pull pour cette demonstration :

```powershell
git switch --detach data-v1
@(Import-Csv .\data\raw\breast_cancer.csv).Count
Get-FileHash .\data\raw\breast_cancer.csv -Algorithm SHA256
.\.venv\Scripts\dvc.exe metrics show
.\.venv\Scripts\dvc.exe status

git switch master
@(Import-Csv .\data\raw\breast_cancer.csv).Count
Get-FileHash .\data\raw\breast_cancer.csv -Algorithm SHA256
.\.venv\Scripts\dvc.exe metrics show
.\.venv\Scripts\dvc.exe status

git diff data-v1 data-v2 -- data/raw/breast_cancer.csv.dvc
.\.venv\Scripts\dvc.exe diff data-v1 data-v2
```

Attendu : 569 lignes sur data-v1, puis 500 lignes sur master qui contient data-v2,
des empreintes de CSV differentes, et des statuts DVC a jour. Git ne restaure que
le pointeur ; DVC restaure le CSV et les autres fichiers correspondants.

Le hook utilise le cache local quand les fichiers y sont disponibles. Si le cache
ne contient pas les donnees demandees, dvc pull peut les telecharger depuis Azure.
Une restauration depuis le cache ne prouve pas un nouveau telechargement Azure.

Captures utiles : contenu du .dvc, premiere execution avec 500 lignes, seconde
execution ignoree, diff du pointeur, push Azure et changements de version avec
les deux comptages. Le fichier CSV reel ne doit jamais etre ajoute a Git.
