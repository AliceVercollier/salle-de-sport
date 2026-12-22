"""
Nodes du pipeline 'feature_engineering' : construction des tables du modèle
à partir des données nettoyées par 'data_processing'.
"""

import pandas as pd

MOIS = [
    "janvier", "fevrier", "mars", "avril", "mai", "juin",
    "juillet", "aout", "septembre", "octobre", "novembre", "decembre",
]
NB_MOIS = 3  # juillet, août, septembre pour une date de référence fin septembre


def _mois_observes(date_reference: str) -> pd.PeriodIndex:
    """Les NB_MOIS mois qui se terminent au mois de la date de référence."""
    return pd.period_range(
        end=pd.Timestamp(date_reference).to_period("M"), periods=NB_MOIS
    )


def _colonnes_mois(date_reference: str) -> list[str]:
    return [f"visites_{MOIS[p.month - 1]}" for p in _mois_observes(date_reference)]


def create_features_visites(visites: pd.DataFrame, date_reference: str) -> pd.DataFrame:
    """Une ligne par id_adherent ayant au moins une visite.

    Colonnes : visites_juillet, visites_aout, visites_septembre,
    evolution_visites (dernier mois − premier mois) et jours_depuis_derniere_visite.
    """
    ref = pd.Timestamp(date_reference)
    mois = _mois_observes(date_reference)
    colonnes_mois = _colonnes_mois(date_reference)

    v = visites.assign(date_visite=pd.to_datetime(visites["date_visite"]))
    v = v.loc[v["date_visite"] <= ref]
    periode = v["date_visite"].dt.to_period("M")

    features = (
        v.loc[periode.isin(mois)]
        .groupby(["id_adherent", periode])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=mois, fill_value=0)
    )
    features.columns = colonnes_mois
    features["evolution_visites"] = features[colonnes_mois[-1]] - features[colonnes_mois[0]]

    derniere_visite = v.groupby("id_adherent")["date_visite"].max()
    features["jours_depuis_derniere_visite"] = (ref - derniere_visite).dt.days

    features.index.name = "id_adherent"
    return features.reset_index()


def create_table_modele(
    adherents: pd.DataFrame, features_visites: pd.DataFrame, date_reference: str
) -> pd.DataFrame:
    """Table du modèle : une ligne par adhérent (left join sur id_adherent).

    Utilisée pour l'historique (avec resilie) comme pour la table à scorer,
    afin que les features soient calculées exactement de la même façon.
    """
    ref = pd.Timestamp(date_reference)
    colonnes_compte = _colonnes_mois(date_reference) + ["evolution_visites"]
    # Sans visite : on prend la longueur de la période observée + 1 jour
    # (fin septembre → 92), soit « plus ancien que toute visite possible ».
    jours_sans_visite = (ref - _mois_observes(date_reference)[0].start_time).days + 1

    table = adherents.merge(features_visites, on="id_adherent", how="left")
    table[colonnes_compte] = table[colonnes_compte].fillna(0).astype(int)
    table["jours_depuis_derniere_visite"] = (
        table["jours_depuis_derniere_visite"].fillna(jours_sans_visite).astype(int)
    )
    table["anciennete_jours"] = (ref - pd.to_datetime(table["date_inscription"])).dt.days

    return table.drop(columns=["date_inscription", "date_resiliation"], errors="ignore")
