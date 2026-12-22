"""
Tests du pipeline 'data_split' : split aléatoire stratifié 70 / 15 / 15.
"""

from pathlib import Path

import pandas as pd
import pytest
from kedro.io import DataCatalog, MemoryDataset
from kedro.runner import SequentialRunner

from salle_de_sport.pipelines.data_split import create_pipeline
from salle_de_sport.pipelines.data_split.nodes import split_train_val_test

PARAMS = {"cible": "resilie", "test_size": 0.15, "val_size": 0.15, "random_state": 42}


@pytest.fixture
def historique():
    """1 000 adhérents, 30 % de résiliés."""
    n = 1000
    return pd.DataFrame(
        {
            "id_adherent": [f"A{i:05d}" for i in range(n)],
            "age": range(n),
            "resilie": ["oui"] * 300 + ["non"] * 700,
        }
    )


def test_split_proportions(historique):
    train, val, test = split_train_val_test(historique, PARAMS)
    assert (len(train), len(val), len(test)) == (700, 150, 150)


def test_split_sans_chevauchement_ni_perte(historique):
    train, val, test = split_train_val_test(historique, PARAMS)
    ids = [set(t["id_adherent"]) for t in (train, val, test)]

    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])
    assert ids[0] | ids[1] | ids[2] == set(historique["id_adherent"])


def test_split_stratifie(historique):
    # Chaque jeu garde le taux de résiliation d'origine (30 %).
    for jeu in split_train_val_test(historique, PARAMS):
        assert (jeu["resilie"] == "oui").mean() == pytest.approx(0.30, abs=0.01)


def test_split_reproductible(historique):
    premier = split_train_val_test(historique, PARAMS)
    second = split_train_val_test(historique, PARAMS)
    for a, b in zip(premier, second):
        pd.testing.assert_frame_equal(a, b)


def test_split_train_val_forment_85_pourcent(historique):
    # train + val = le jeu de validation croisée, le test reste à part.
    train, val, _ = split_train_val_test(historique, PARAMS)
    assert len(train) + len(val) == pytest.approx(0.85 * len(historique))


def test_split_garde_les_colonnes(historique):
    for jeu in split_train_val_test(historique, PARAMS):
        assert list(jeu.columns) == list(historique.columns)


# --- données réelles --------------------------------------------------------

FICHIER_FEATURES = (
    Path(__file__).parents[3] / "data" / "04_feature" / "historique_features.parquet"
)


@pytest.mark.skipif(
    not FICHIER_FEATURES.exists(),
    reason="features absentes : lancer d'abord le pipeline feature_engineering",
)
def test_split_donnees_reelles():
    historique = pd.read_parquet(FICHIER_FEATURES)
    train, val, test = split_train_val_test(historique, PARAMS)

    assert len(train) + len(val) + len(test) == len(historique)
    taux = (historique["resilie"] == "oui").mean()
    for jeu in (train, val, test):
        assert (jeu["resilie"] == "oui").mean() == pytest.approx(taux, abs=0.02)


# --- pipeline complet -------------------------------------------------------


def test_pipeline_data_split(historique):
    catalog = DataCatalog(
        {
            "historique_features": MemoryDataset(historique),
            "params:split": MemoryDataset(PARAMS),
            "train": MemoryDataset(),
            "val": MemoryDataset(),
            "test": MemoryDataset(),
        }
    )
    SequentialRunner().run(create_pipeline(), catalog)

    tailles = [len(catalog.load(n)) for n in ("train", "val", "test")]
    assert tailles == [700, 150, 150]
