"""Data layout under data/; edit DEFAULT_ROOT or pass root= when the data moves."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = DEFAULT_ROOT

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))

    @property
    def base_bde(self):
        return self.root / "base_bde_dataset.csv.gz"

    @property
    def external_test(self):
        return self.root / "external_test_set.csv"

    @property
    def pubchem(self):
        return self.root / "pubchem_pfas_pool.csv.gz"

    def round_dir(self, round_number):
        if round_number < 1:
            raise ValueError("AL round numbers start at 1")
        return self.root / "al_rounds" / f"round_{round_number:02d}"

    def pool(self, round_number):
        return self.round_dir(round_number) / "pool.csv"

    def selection(self, round_number):
        return self.round_dir(round_number) / "selection.csv"

    def labels(self, round_number):
        return self.round_dir(round_number) / "labels.csv"

    def checkpoint(self, cycle, member):
        if cycle < 0 or member < 1:
            raise ValueError("Require cycle >= 0 and member >= 1")
        if cycle == 0:
            name = "bde_pretrained.pt" if member == 1 else f"bde_pretrained_seed{member}.pt"
            return self.root / "pretrained_checkpoints" / name
        return self.round_dir(cycle) / "checkpoints" / f"bde_finetuned_{member}.pt"
