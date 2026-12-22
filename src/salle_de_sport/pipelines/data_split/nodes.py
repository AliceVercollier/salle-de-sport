"""
Nodes du pipeline 'data_split' : découpage aléatoire stratifié de l'historique.
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def split_train_val_test(
    df: pd.DataFrame, params: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe l'historique en train / val / test, stratifié sur la cible.

    1. On met d'abord `test_size` de côté pour le test (jamais touché avant
       l'évaluation finale).
    2. On découpe le reste en train et val, pour que val fasse `val_size`
       du total.

    train + val forment donc exactement le jeu (1 - test_size) à utiliser
    pour la validation croisée.

    params :
        cible        : colonne à prédire (ex. "resilie")
        test_size    : part du total pour le test (ex. 0.15)
        val_size     : part du total pour la validation (ex. 0.15)
        random_state : graine, pour un découpage reproductible
    """
    cible = params["cible"]
    test_size = params["test_size"]
    val_size = params["val_size"]
    random_state = params["random_state"]

    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[cible], random_state=random_state
    )
    # val_size est exprimé en part du total : on le ramène à la part du reste.
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        stratify=train_val[cible],
        random_state=random_state,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
