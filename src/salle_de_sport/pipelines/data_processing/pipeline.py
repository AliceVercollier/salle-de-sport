"""
Pipeline 'data_processing' : nettoyage des trois fichiers bruts.
"""

from kedro.pipeline import Node, Pipeline

from .nodes import nettoyer_adherents, nettoyer_visites


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=nettoyer_adherents,
                inputs="adherents_historique",
                outputs="adherents_historique_clean",
                name="nettoyer_adherents_historique",
            ),
            Node(
                func=nettoyer_adherents,
                inputs="adherents_a_scorer",
                outputs="adherents_a_scorer_clean",
                name="nettoyer_adherents_a_scorer",
            ),
            Node(
                func=nettoyer_visites,
                inputs="visites",
                outputs="visites_clean",
                name="nettoyer_visites",
            ),
        ]
    )
