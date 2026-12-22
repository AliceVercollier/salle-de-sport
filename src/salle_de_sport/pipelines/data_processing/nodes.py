"""
Nodes de nettoyage du pipeline 'data_processing'.
"""

import pandas as pd


def harmoniser_clubs(df: pd.DataFrame) -> pd.DataFrame:
    """Met les noms de club au format 'Paris' : sans espaces autour, majuscule initiale."""
    df = df.copy()
    df["club"] = df["club"].str.strip().str.title()
    return df


def supprimer_doublons(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les lignes identiques sur toutes les colonnes (garde la première)."""
    return df.drop_duplicates().reset_index(drop=True)


def nettoyer_adherents(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie un fichier d'adhérents (historique ou à scorer).

    Les clubs sont harmonisés avant la déduplication, pour que deux lignes
    ne différant que par 'Paris' / 'PARIS ' soient bien reconnues comme doublons.
    """
    return supprimer_doublons(harmoniser_clubs(df))


def nettoyer_visites(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie le fichier des visites."""
    return supprimer_doublons(df)
