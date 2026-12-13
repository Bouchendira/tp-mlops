
"""Etape 2 : controle de qualite des donnees."""

import sys
from pathlib import Path

import pandas as pd

COLONNES_ATTENDUES = 14
SEUIL_NULLS = 0.05
MIN_LIGNES = 150
COLONNE_CIBLE = "target"

FICHIER_VALIDATION = Path("reports/validation.ok")


def valider(chemin: str) -> list[str]:
    """Renvoie la liste des problemes trouves."""

    df = pd.read_csv(chemin)
    problemes = []

    # 1. Verifier le nombre de colonnes
    if df.shape[1] != COLONNES_ATTENDUES:
        problemes.append(
            f"{df.shape[1]} colonnes au lieu de "
            f"{COLONNES_ATTENDUES}"
        )

    # 2. Verifier le nombre de lignes
    if len(df) < MIN_LIGNES:
        problemes.append(
            f"lot trop petit : {len(df)} lignes"
        )

    # 3. Verifier les valeurs manquantes
    taux = df.isna().mean()

    for col, t in taux[taux > SEUIL_NULLS].items():
        problemes.append(
            f"{col} : {t:.0%} de valeurs manquantes"
        )

    # 4. Verifier la presence de la cible
    if COLONNE_CIBLE not in df.columns:
        problemes.append(
            f"colonne cible '{COLONNE_CIBLE}' absente"
        )
        return problemes

    # 5. Verifier que les features sont numeriques
    features = df.drop(columns=COLONNE_CIBLE)

    non_numeriques = features.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if non_numeriques:
        problemes.append(
            f"colonnes non numeriques : {non_numeriques}"
        )
    else:
        # 6. Verifier les valeurs negatives
        if (features < 0).any().any():
            problemes.append(
                "valeurs negatives impossibles "
                "pour des mesures chimiques"
            )

    # 7. Verifier les classes
    classes = set(
        df[COLONNE_CIBLE].dropna().unique()
    )

    if not classes <= {0, 1, 2}:
        problemes.append("classe inconnue")

    return problemes


if __name__ == "__main__":

    chemin = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "data/vins.csv"
    )

    # Supprimer un ancien marqueur avant chaque validation
    FICHIER_VALIDATION.parent.mkdir(
        parents=True, exist_ok=True
    )
    FICHIER_VALIDATION.unlink(missing_ok=True)

    try:
        erreurs = valider(chemin)

        if erreurs:
            for erreur in erreurs:
                print("ERREUR QUALITE :", erreur)

            sys.exit(1)

        # Marqueur utilise par le pipeline DVC
        FICHIER_VALIDATION.write_text(
            "Validation des donnees reussie.\n",
            encoding="utf-8"
        )

        print("QUALITE OK : les donnees sont valides.")
        sys.exit(0)

    except FileNotFoundError:
        print(f"ERREUR : fichier introuvable : {chemin}")
        sys.exit(1)

    except Exception as e:
        print(f"ERREUR VALIDATION : {e}")
        sys.exit(1)
