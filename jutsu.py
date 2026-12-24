"""Loads jutsu and follows the player's progress through their sign sequences."""
import json

from signs import SIGNS

HOLD = 0.3      # seconds a sign must be held to count
TIMEOUT = 3.0   # seconds allowed between signs
DROPOUT = 0.2   # seconds a held sign may flicker out without restarting the hold


def load_jutsu(path, effects):
    with open(path, encoding="utf-8") as f:
        jutsu = json.load(f)
    for j in jutsu:
        missing = {"name", "signs", "effect"} - j.keys()
        if missing:
            raise ValueError(f"{path}: {j.get('name', 'a jutsu')} is missing {', '.join(sorted(missing))}")
        unknown = [s for s in j["signs"] if s not in SIGNS]
        if unknown or not j["signs"]:
            raise ValueError(f"{path}: {j['name']} needs signs from {', '.join(SIGNS)}; got {j['signs']}")
        if j["effect"] not in effects:
            raise ValueError(f"{path}: {j['name']} has effect '{j['effect']}'; choose from {', '.join(effects)}")
    for a in jutsu:
        for b in jutsu:
            if a is not b and b["signs"][:len(a["signs"])] == a["signs"]:
                raise ValueError(f"{path}: {b['name']} can never finish, because {a['name']} completes first")
    return jutsu


class SequenceTracker:
    def __init__(self, jutsu):
        self.jutsu = jutsu
        self.reset()

    def reset(self):
        self.done = []
        self.failed_at = None   # when a sequence last broke, for the on-screen flash
        self._accepted_at = 0
        self._release()

    def _release(self):
        self._held = None
        self._counted = False

    def _fits(self, signs):
        return any(j["signs"][:len(signs)] == signs for j in self.jutsu)

    def update(self, sign, now):
        """Feed the sign seen at time `now`. Returns a jutsu when one is completed."""
        if self.done and now - self._accepted_at > TIMEOUT:
            self.done = []
            self.failed_at = now

        if sign is None:
            if self._held and now - self._seen_at > DROPOUT:
                self._release()
            return None
        if sign != self._held:
            self._held, self._since, self._counted = sign, now, False
        self._seen_at = now
        if self._counted or now - self._since < HOLD:
            return None
        self._counted = True
        return self._accept(sign, now)

    def _accept(self, sign, now):
        if self._fits(self.done + [sign]):
            self.done.append(sign)
        elif self.done and sign == self.done[-1]:
            return None     # the same sign seen again after a flicker, not a mistake
        else:
            if self.done:
                self.failed_at = now
            self.done = [sign] if self._fits([sign]) else []
        self._accepted_at = now
        for j in self.jutsu:
            if j["signs"] == self.done:
                self.done = []
                return j
        return None
