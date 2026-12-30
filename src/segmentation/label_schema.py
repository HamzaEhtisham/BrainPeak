"""Canonical tumor sub-region labels shared by backend and API clients."""

from enum import IntEnum


class TumorLabel(IntEnum):
    BACKGROUND = 0
    EDEMA = 1
    NON_ENHANCING_CORE = 2
    ENHANCING_TUMOR = 3


TUMOR_LABELS = {
    int(TumorLabel.BACKGROUND): {"name": "Background", "color": "#0b1220"},
    int(TumorLabel.EDEMA): {"name": "Edema", "color": "#3491ff"},
    int(TumorLabel.NON_ENHANCING_CORE): {"name": "Non-enhancing core", "color": "#ffd43b"},
    int(TumorLabel.ENHANCING_TUMOR): {"name": "Enhancing tumor", "color": "#ff414d"},
}
