"""Offline reference for the 0.10.2-based Honda Clarity fork's EPS calibration. Not used for control.

Modified racks (2x/3x) are passive in this port. Their nonlinear torque maps cannot be expressed by the scalar
CarControllerParams.STEER_MAX, so they are kept here only to compare behavior and classify recorded firmware.
Copied from honda/interface.py (HONDA_CLARITY branch), honda/values.py (CarControllerParams lookup),
honda/carcontroller.py (torque conversion) and honda/fingerprints.py at LEGACY_SOURCE.
"""
from dataclasses import dataclass

import numpy as np

LEGACY_SOURCE = "daji9977/opendbc@3078dc916fcfb0b283f535427a63922da0f757d4"

# logged by the legacy fork as a fingerprint ECU, now a logging-only extra ECU
COMBINATION_METER_FW = (b'78109-TRW-A020\x00\x00', b'78109-TRW-A030\x00\x00')


@dataclass(frozen=True)
class LegacyEpsProfile:
  name: str
  eps_fw: tuple[bytes, ...]
  torque_bp: tuple[int, ...]
  torque_v: tuple[int, ...]
  kp_v: float
  ki_v: float

  @property
  def steer_max(self) -> int:
    return self.torque_bp[-1]

  def apply_torque(self, limited_torque: float) -> int:
    # signed lookup mirrored around zero, then truncated towards zero, positive when steering right
    bp, v = list(self.torque_bp), list(self.torque_v)
    lookup_bp = [-x for x in bp][1:][::-1] + bp
    lookup_v = [-x for x in v][1:][::-1] + v
    return int(np.interp(-limited_torque * self.steer_max, lookup_bp, lookup_v))


STOCK = LegacyEpsProfile("stock", (b'39990-TRW-A020\x00\x00',), (0, 2560), (0, 2560), 0.8, 0.24)
MOD_2X = LegacyEpsProfile("2x", (b'39990-TRW,A020\x00\x00',), (0, 0xA00, 0x2800), (0, 2560, 3840), 0.3, 0.1)
MOD_3X = LegacyEpsProfile("3x", (b'39990,TRW,A020\x00\x00',), (0, 0xA00, 0x3C00), (0, 2560, 3840), 0.1575, 0.05175)
PROFILES = (STOCK, MOD_2X, MOD_3X)


def legacy_eps_profile(eps_fw_versions: list[bytes]) -> LegacyEpsProfile:
  # The legacy rule only checked punctuation, so any other firmware, including unknown or missing, became stock.
  # 2x was checked before 3x.
  if any(b"-" in fw and b"," in fw for fw in eps_fw_versions):
    return MOD_2X
  if any(b"-" not in fw and b"," in fw for fw in eps_fw_versions):
    return MOD_3X
  return STOCK
