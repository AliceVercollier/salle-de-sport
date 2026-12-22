"""
Pipeline 'feature_engineering' : construction des tables du modèle
à partir des sorties de 'data_processing'.
"""

from kedro.pipeline import Node, Pipeline

from .nodes import create_features_visites, create_table_modele


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=create_features_visites,
                inputs=["visites_clean", "params:date_reference"],
                outputs="features_visites",
                name="create_features_visites",
            ),
            # Même fonction pour les deux tables : features identiques
            # à l'entraînement et au scoring.
            Node(
                func=create_table_modele,
                inputs=[
                    "adherents_historique_clean",
                    "features_visites",
                    "params:date_reference",
                ],
                outputs="historique_features",
                name="create_historique_features",
            ),
            Node(
                func=create_table_modele,
                inputs=[
                    "adherents_a_scorer_clean",
                    "features_visites",
                    "params:date_reference",
                ],
                outputs="a_scorer_features",
                name="create_a_scorer_features",
            ),
        ]
    )
