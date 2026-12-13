
"""Etape 3 : entrainement et suivi avec MLflow."""

import hashlib
import itertools
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    cross_val_score,
    train_test_split,
)

# --------------------------------------------------
# 1. Charger les parametres
# --------------------------------------------------

with open("params.yaml", "r", encoding="utf-8") as f:
    P = yaml.safe_load(f)["entrainement"]

# --------------------------------------------------
# 2. Configuration MLflow
# --------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("vins-classification")

# --------------------------------------------------
# 3. Charger les donnees
# --------------------------------------------------

chemin_donnees = Path("data/vins.csv")

vins = pd.read_csv(chemin_donnees)

COLONNE_CIBLE = "target"

if COLONNE_CIBLE not in vins.columns:
    raise ValueError(
        f"La colonne '{COLONNE_CIBLE}' est absente."
    )

X = vins.drop(columns=COLONNE_CIBLE)
y = vins[COLONNE_CIBLE]

# Empreinte SHA256 des donnees
empreinte = hashlib.sha256(
    chemin_donnees.read_bytes()
).hexdigest()

# --------------------------------------------------
# 4. Separation train / test
# --------------------------------------------------

X_tr, X_te, y_tr, y_te = train_test_split(
    X,
    y,
    test_size=P["test_size"],
    random_state=P["seed"],
    stratify=y,
)

# --------------------------------------------------
# 5. Entrainement des 9 variantes
# --------------------------------------------------

resultats = []

for n, d in itertools.product(
    P["n_estimators"],
    P["max_depth"],
):

    with mlflow.start_run(
        run_name=f"rf-{n}-{d}"
    ) as run:

        # Tags
        mlflow.set_tag(
            "donnees_sha256",
            empreinte
        )

        # Hyperparametres
        mlflow.log_params({
            "n_estimators": n,
            "max_depth": d,
            "seed": P["seed"],
        })

        # Creation du modele
        modele = RandomForestClassifier(
            n_estimators=n,
            max_depth=d,
            random_state=P["seed"],
        )

        # Validation croisee 5-fold
        scores_cv = cross_val_score(
            modele,
            X_tr,
            y_tr,
            cv=5,
            scoring="accuracy",
        )

        cv = scores_cv.mean()

        # Entrainement final sur train
        modele.fit(X_tr, y_tr)

        # Metriques
        metriques = {
            "acc_train": modele.score(X_tr, y_tr),
            "acc_test": modele.score(X_te, y_te),
            "cv_mean": cv,
        }

        mlflow.log_metrics(metriques)

        # Enregistrer le modele dans MLflow
        mlflow.sklearn.log_model(
            modele,
            artifact_path="modele",
            input_example=X_te.head(2),
        )

        # Sauvegarder les resultats
        resultats.append({
            "cv": cv,
            "n": n,
            "depth": d,
            "run_id": run.info.run_id,
            "modele": modele,
            "metriques": metriques,
        })

        print(
            f"Run rf-{n}-{d} : "
            f"CV={cv:.3f}, "
            f"Test={metriques['acc_test']:.3f}"
        )

# --------------------------------------------------
# 6. Selection du meilleur modele
# --------------------------------------------------

meilleur = max(
    resultats,
    key=lambda r: (
        r["cv"],
        -r["n"],
        -r["depth"],
    ),
)

modele = meilleur["modele"]
metriques = meilleur["metriques"]
run_id = meilleur["run_id"]
n = meilleur["n"]
d = meilleur["depth"]

# --------------------------------------------------
# 7. Sauvegarder le modele final
# --------------------------------------------------

Path("modeles").mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    modele,
    "modeles/modele_final.pkl"
)

Path("modeles/run_id.txt").write_text(
    run_id,
    encoding="utf-8"
)

# Sauvegarder les metriques
with open(
    "metriques.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metriques,
        f,
        indent=2
    )

# --------------------------------------------------
# 8. Afficher le meilleur resultat
# --------------------------------------------------

print("\n========== MEILLEUR MODELE ==========")

print(f"n_estimators : {n}")
print(f"max_depth    : {d}")
print(f"CV accuracy  : {metriques['cv_mean']:.3f}")
print(f"Test accuracy: {metriques['acc_test']:.3f}")
print(f"Run ID       : {run_id}")

print("\nModele sauvegarde dans modeles/modele_final.pkl")
