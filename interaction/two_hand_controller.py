"""Exclusive object ownership shared by independent hand states."""

from __future__ import annotations

from interaction.interaction_models import HandId


class TwoHandController:
    """Guarantee one owner per object and one object per hand."""

    def __init__(self) -> None:
        self._object_owner: dict[str, HandId] = {}
        self._hand_object: dict[HandId, str] = {}

    def acquire(self, hand: HandId, object_id: str) -> bool:
        if hand in self._hand_object or object_id in self._object_owner:
            return False
        self._hand_object[hand] = object_id
        self._object_owner[object_id] = hand
        return True

    def release(self, hand: HandId) -> str | None:
        object_id = self._hand_object.pop(hand, None)
        if object_id is not None:
            self._object_owner.pop(object_id, None)
        return object_id

    def object_for(self, hand: HandId) -> str | None:
        return self._hand_object.get(hand)

    def owner_of(self, object_id: str) -> HandId | None:
        return self._object_owner.get(object_id)

    @property
    def any_owned(self) -> bool:
        return bool(self._hand_object)
