"""The effects jutsu.json can use."""
from fire import Fire
from lightning import Lightning
from smoke import Smoke

EFFECTS = {"fire": Fire, "lightning": Lightning, "smoke": Smoke}
