from ..base.regressor import Regressor
from .pipeline import Pipeline
from .tournament import ModelTournament
from .transformers import ColumnTransformer, FeatureUnion
from .wrappers import AlertSuppressionWrapper


class ChampionChallenger(ModelTournament):
    """Backward-compatible two-model champion/challenger via ``ModelTournament``.

    Accepts the old positional API::

        cc = ChampionChallenger(champion_model, challenger_model)

    which maps to ``ModelTournament({"champion": ..., "challenger": ...})``.
    """

    def __init__(
        self,
        champion: Regressor,
        challenger: Regressor,
        **kwargs: object,
    ) -> None:
        super().__init__(
            models={"champion": champion, "challenger": challenger},
            **kwargs,  # type: ignore[arg-type]
        )


__all__ = [
    "Pipeline",
    "FeatureUnion",
    "ColumnTransformer",
    "ModelTournament",
    "ChampionChallenger",
    "AlertSuppressionWrapper",
]
