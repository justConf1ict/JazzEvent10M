"""Optional time- and voice-limited expression projections."""

import json
from dataclasses import dataclass

import torch

from .counterpoint_heads import ROLES, Refrain
from .midi import digest


@dataclass(frozen=True)
class Region:
    start: float
    end: float
    role: str
    curve: str
    bank: Refrain

    def __post_init__(self):
        if (
            not 0 <= self.start < self.end
            or self.role not in ROLES
            or self.curve not in ("level", "rise", "fall")
        ):
            raise ValueError("Invalid local weight region")

    def contains(self, t, role):
        return role == self.role and self.start <= t < self.end

    def project(self, prior, t, role):
        if not self.contains(t, role):
            return prior
        row = self.bank.expression[ROLES.index(role)]
        phase = (t - self.start) / (self.end - self.start)
        value = {"level": 1.0, "rise": phase, "fall": 1.0 - phase}[self.curve]
        return torch.lerp(prior, row, value)

    def fingerprint(self, base):
        if base.fingerprint() == self.bank.fingerprint():
            return base.fingerprint()
        return digest(
            json.dumps(
                [base.fingerprint(), self.bank.fingerprint(), self.start, self.end, self.role, self.curve]
            ).encode()
        )
