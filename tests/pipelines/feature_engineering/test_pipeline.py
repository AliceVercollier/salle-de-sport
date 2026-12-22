"""
Tests du pipeline 'feature_engineering' : une ligne par client, et autant de
lignes par table qu'en entrée.
"""

from pathlib import Path

import pandas as pd
import pytest
from kedro.io import DataCatalog, MemoryDataset
from kedro.runner import SequentialRunner

from salle_de_sport.pipelines.feature_engineering import create_pipeline
from salle_de_sport.pipelines.feature_engineering.nodes import (
    create_features_visites,
    create_table_modele,
)

DATE_REFERENCE = "2026-09-30"


@pytest.fixture
def adherents():
    """Adhérents déjà nettoyés (sortie de data_processing)."""
    return pd.DataFrame(
        {
            "id_adherent": ["A1", "A2", "A3", "A4", "A5"],
            "age": [30, None, 45, 22, 50],
            "club": ["Paris", "Paris", "Lyon", "Lille", "Bordeaux"],
            "abonnement": ["mensuel", "annuel", "etudiant", "mensuel", "annuel"],
            "date_inscription": ["2025-01-01"] * 5,
        }
    )


@pytest.fixture
def visites():
    """A1 vient plusieurs fois (dont 2 fois le même jour), A2 une seule fois,
    A9 n'est pas adhérent. A3, A4, A5 ne viennent jamais."""
    return pd.DataFrame(
        {
            "id_adherent": ["A1", "A1", "A1", "A1", "A2", "A9"],
            "date_visite": [
                "2026-07-03", "2026-07-03", "2026-08-10", "2026-09-28",
                "2026-07-15", "2026-09-01",
            ],
            "duree_minutes": [60, 30, 45, 90, 60, 30],
        }
    )


# --- create_features_visites ------------------------------------------------


def test_create_features_visites_une_ligne_par_client_venu(visites):
    features = create_features_visites(visites, DATE_REFERENCE)

    assert features["id_adherent"].is_unique
    assert set(features["id_adherent"]) == set(visites["id_adherent"])


# --- create_table_modele ----------------------------------------------------


@pytest.mark.parametrize("avec_resilie", [True, False], ids=["historique", "a_scorer"])
def test_create_table_modele_meme_nombre_de_lignes(adherents, visites, avec_resilie):
    # Même fonction pour les deux tables : chacune garde son nombre de lignes.
    if avec_resilie:
        adherents = adherents.assign(resilie="non")
    features = create_features_visites(visites, DATE_REFERENCE)

    table = create_table_modele(adherents, features, DATE_REFERENCE)

    assert len(table) == len(adherents)
    assert table["id_adherent"].is_unique
    assert set(table["id_adherent"]) == set(adherents["id_adherent"])
    assert ("resilie" in table.columns) == avec_resilie


def test_create_table_modele_garde_les_adherents_sans_visite(adherents, visites):
    features = create_features_visites(visites, DATE_REFERENCE)
    table = create_table_modele(adherents, features, DATE_REFERENCE)

    # A3, A4, A5 ne sont jamais venus : ils sont bien là, chacun une fois.
    sans_visite = table[table["id_adherent"].isin(["A3", "A4", "A5"])]
    assert len(sans_visite) == 3


def test_create_table_modele_n_ajoute_pas_les_visiteurs_inconnus(adherents, visites):
    # A9 a des visites mais n'est pas adhérent : il ne doit pas créer de ligne.
    features = create_features_visites(visites, DATE_REFERENCE)
    table = create_table_modele(adherents, features, DATE_REFERENCE)

    assert "A9" not in set(table["id_adherent"])


# --- données réelles --------------------------------------------------------

DOSSIER_CLEAN = Path(__file__).parents[3] / "data" / "02_intermediate"


@pytest.mark.skipif(
    not (DOSSIER_CLEAN / "visites_clean.parquet").exists(),
    reason="données nettoyées absentes : lancer d'abord le pipeline data_processing",
)
@pytest.mark.parametrize(
    "table_clean",
    ["adherents_historique_clean", "adherents_a_scorer_clean"],
)
def test_donnees_reelles_une_ligne_par_client(table_clean):
    # Sur les vraies données : autant de lignes en sortie qu'en entrée.
    adherents = pd.read_parquet(DOSSIER_CLEAN / f"{table_clean}.parquet")
    visites = pd.read_parquet(DOSSIER_CLEAN / "visites_clean.parquet")

    features = create_features_visites(visites, DATE_REFERENCE)
    table = create_table_modele(adherents, features, DATE_REFERENCE)

    assert len(table) == len(adherents)
    assert table["id_adherent"].is_unique


# --- pipeline complet -------------------------------------------------------


def test_pipeline_feature_engineering(adherents, visites):
    historique = adherents.assign(resilie="non")
    catalog = DataCatalog(
        {
            "adherents_historique_clean": MemoryDataset(historique),
            "adherents_a_scorer_clean": MemoryDataset(adherents),
            "visites_clean": MemoryDataset(visites),
            "params:date_reference": MemoryDataset(DATE_REFERENCE),
            "features_visites": MemoryDataset(),
            "historique_features": MemoryDataset(),
            "a_scorer_features": MemoryDataset(),
        }
    )
    SequentialRunner().run(create_pipeline(), catalog)

    historique_features = catalog.load("historique_features")
    a_scorer_features = catalog.load("a_scorer_features")

    for table, entree in [(historique_features, historique), (a_scorer_features, adherents)]:
        assert len(table) == len(entree)
        assert table["id_adherent"].is_unique

    assert "resilie" in historique_features.columns
    assert "resilie" not in a_scorer_features.columns
