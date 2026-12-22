"""
Tests du pipeline 'data_processing' : nettoyage des fichiers bruts.
"""

import pandas as pd
import pytest
from kedro.io import DataCatalog, MemoryDataset
from kedro.runner import SequentialRunner

from salle_de_sport.pipelines.data_processing import create_pipeline
from salle_de_sport.pipelines.data_processing.nodes import (
    harmoniser_clubs,
    nettoyer_adherents,
    nettoyer_visites,
    supprimer_doublons,
)

VILLES = {"Bordeaux", "Lille", "Lyon", "Nantes", "Paris"}


@pytest.fixture
def adherents():
    """Petit jeu d'adhérents contenant les anomalies vues dans les données brutes."""
    return pd.DataFrame(
        {
            "id_adherent": ["A1", "A2", "A3", "A4", "A4", "A5"],
            "age": [30, None, 45, 22, 22, 50],
            "club": ["Paris", "PARIS", "Lyon ", "lille", "lille", "  BORDEAUX  "],
            "abonnement": ["mensuel", "annuel", "etudiant", "mensuel", "mensuel", "annuel"],
            "date_inscription": ["2025-01-01"] * 6,
        }
    )


@pytest.fixture
def visites():
    return pd.DataFrame(
        {
            "id_adherent": ["A1", "A1", "A1", "A2"],
            "date_visite": ["2026-08-01", "2026-08-01", "2026-08-01", "2026-08-02"],
            "duree_minutes": [60, 60, 30, 45],
        }
    )


# --- harmoniser_clubs -------------------------------------------------------


def test_harmoniser_clubs_format_ville(adherents):
    result = harmoniser_clubs(adherents)
    assert result["club"].tolist() == ["Paris", "Paris", "Lyon", "Lille", "Lille", "Bordeaux"]


def test_harmoniser_clubs_sans_espaces(adherents):
    result = harmoniser_clubs(adherents)
    assert (result["club"] == result["club"].str.strip()).all()


def test_harmoniser_clubs_ne_modifie_pas_l_entree(adherents):
    avant = adherents.copy()
    harmoniser_clubs(adherents)
    pd.testing.assert_frame_equal(adherents, avant)


def test_harmoniser_clubs_ne_touche_pas_les_autres_colonnes(adherents):
    result = harmoniser_clubs(adherents)
    autres = adherents.columns.drop("club")
    pd.testing.assert_frame_equal(result[autres], adherents[autres])


# --- supprimer_doublons -----------------------------------------------------


def test_supprimer_doublons_retire_les_lignes_identiques(visites):
    result = supprimer_doublons(visites)
    assert len(result) == 3
    assert not result.duplicated().any()


def test_supprimer_doublons_garde_les_doublons_partiels(visites):
    # Même adhérent, même jour, durée différente : ce n'est pas un doublon complet.
    result = supprimer_doublons(visites)
    a1 = result[(result["id_adherent"] == "A1") & (result["date_visite"] == "2026-08-01")]
    assert sorted(a1["duree_minutes"]) == [30, 60]


def test_supprimer_doublons_reindexe(visites):
    result = supprimer_doublons(visites)
    assert result.index.tolist() == list(range(len(result)))


# --- nettoyer_adherents -----------------------------------------------------


def test_nettoyer_adherents_clubs_et_doublons(adherents):
    result = nettoyer_adherents(adherents)
    assert set(result["club"]) <= VILLES
    assert not result.duplicated().any()
    assert result["id_adherent"].tolist() == ["A1", "A2", "A3", "A4", "A5"]


def test_nettoyer_adherents_doublon_apres_harmonisation():
    # Deux lignes qui ne diffèrent que par l'orthographe du club sont des doublons.
    df = pd.DataFrame({"id_adherent": ["A1", "A1"], "club": ["Paris", "PARIS "]})
    result = nettoyer_adherents(df)
    assert len(result) == 1
    assert result.loc[0, "club"] == "Paris"


def test_nettoyer_adherents_ne_touche_pas_aux_ages(adherents):
    result = nettoyer_adherents(adherents)
    # L'âge manquant de A2 doit rester manquant (imputation faite après le split).
    assert pd.isna(result.loc[result["id_adherent"] == "A2", "age"]).all()


# --- nettoyer_visites -------------------------------------------------------


def test_nettoyer_visites(visites):
    result = nettoyer_visites(visites)
    assert len(result) == 3
    assert not result.duplicated().any()
    pd.testing.assert_index_equal(result.columns, visites.columns)


# --- pipeline complet -------------------------------------------------------


def test_pipeline_data_processing(adherents, visites):
    catalog = DataCatalog(
        {
            "adherents_historique": MemoryDataset(adherents),
            "adherents_a_scorer": MemoryDataset(adherents),
            "visites": MemoryDataset(visites),
            "adherents_historique_clean": MemoryDataset(),
            "adherents_a_scorer_clean": MemoryDataset(),
            "visites_clean": MemoryDataset(),
        }
    )
    SequentialRunner().run(create_pipeline(), catalog)

    for nom in ["adherents_historique_clean", "adherents_a_scorer_clean"]:
        df = catalog.load(nom)
        assert set(df["club"]) <= VILLES
        assert not df.duplicated().any()
    assert not catalog.load("visites_clean").duplicated().any()
