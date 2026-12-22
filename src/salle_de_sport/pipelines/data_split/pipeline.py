"""
Pipeline 'data_split' : train / val / test à partir de l'historique.
"""

from kedro.pipeline import Node, Pipeline

from .nodes import split_train_val_test


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=split_train_val_test,
                inputs=["historique_features", "params:split"],
                outputs=["train", "val", "test"],
                name="split_train_val_test",
            ),
        ]
    )
