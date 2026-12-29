"""
Smoothing: do not believe a change until it has been seen several times.

A single frame can be wrong. The detector might miss a car because of glare,
or see one for a moment as somebody drives past. If the dashboard followed
every frame blindly, spots would flicker.

So each spot keeps two things:
  * its confirmed state (what the dashboard shows), and
  * a counter of how many frames in a row have disagreed with that state.

Only when the counter reaches confirm_frames does the confirmed state flip.
Any frame that agrees with the confirmed state resets the counter to zero.
"""

from __future__ import annotations


class SpotSmoother:
    def __init__(self, spot_ids: list[int], confirm_frames: int):
        self.confirm_frames = max(1, int(confirm_frames))
        self.state: dict[int, bool | None] = {spot_id: None for spot_id in spot_ids}
        self.disagreements: dict[int, int] = {spot_id: 0 for spot_id in spot_ids}

    def update(self, raw: dict[int, bool]) -> list[tuple[int, bool]]:
        """
        Feed in one frame's raw result. Returns the spots whose confirmed state
        changed, as (spot_id, new_state) pairs.
        """
        changes = []
        for spot_id, seen in raw.items():
            current = self.state.get(spot_id)
            if current is None:
                # Very first frame: we have nothing better, so accept it.
                self.state[spot_id] = seen
                self.disagreements[spot_id] = 0
            elif seen == current:
                self.disagreements[spot_id] = 0
            else:
                self.disagreements[spot_id] += 1
                if self.disagreements[spot_id] >= self.confirm_frames:
                    self.state[spot_id] = seen
                    self.disagreements[spot_id] = 0
                    changes.append((spot_id, seen))
        return changes

    def snapshot(self) -> dict[int, bool]:
        """The confirmed state of every spot right now."""
        return {spot_id: bool(state) for spot_id, state in self.state.items()}
