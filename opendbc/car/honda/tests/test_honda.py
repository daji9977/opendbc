import re
import unittest
from collections import Counter
from unittest import mock

import numpy as np

from opendbc.can import CANPacker
from opendbc.can.parser import CANParser
from opendbc.car import DT_CTRL, Bus, gen_empty_fingerprint, rate_limit, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.extra_cars import CAR as EXTRA
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.honda import interface as honda_interface
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda import hondacan
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.interface import clarity_stock_eps
from opendbc.car.honda.tests.clarity_eps_profiles import COMBINATION_METER_FW, LEGACY_SOURCE, MOD_2X, MOD_3X, PROFILES, STOCK, \
                                                         legacy_eps_profile
from opendbc.car.honda.values import CAR, DBC, FW_QUERY_CONFIG, CarControllerParams, HondaFlags, HondaSafetyFlags
from opendbc.car.interfaces import get_torque_params

Ecu = structs.CarParams.Ecu
CarFw = structs.CarParams.CarFw
SafetyModel = structs.CarParams.SafetyModel

UNKNOWN_EPS_FW = b'39990-TRW-A030\x00\x00'


def clarity_fw(eps: bytes | None = STOCK.eps_fw[0], vsa: bytes | None = None, extra: tuple = ()) -> list:
  fw = []
  for (ecu, addr, sub_addr), versions in FW_VERSIONS[CAR.HONDA_CLARITY].items():
    version = eps if ecu == Ecu.eps else (vsa or versions[0]) if ecu == Ecu.vsa else versions[0]
    if version is not None:
      fw.append(CarFw(ecu=ecu, fwVersion=version, address=addr, subAddress=sub_addr or 0, brand='honda'))
  return fw + list(extra)


def clarity_params(car_fw: list, is_release: bool = False):
  fingerprint = gen_empty_fingerprint()
  fingerprint[0] = {0x184: 8, 0x1A3: 8}  # HYBRID_BRAKE_ERROR, GEARBOX_AUTO
  return interfaces[CAR.HONDA_CLARITY].get_params(CAR.HONDA_CLARITY, fingerprint, car_fw, False, is_release, False)


class TestHondaFingerprint(unittest.TestCase):
  def test_tja_bosch_only(self):
    for car_model in CAR:
      if car_model.config.flags & HondaFlags.BOSCH_TJA_CONTROL:
        assert car_model.config.flags & HondaFlags.BOSCH, "Nidec car found with TJA control"


class TestHondaClarityPlatform(unittest.TestCase):
  def test_params(self):
    CP = clarity_params(clarity_fw())
    assert CP.flags & HondaFlags.NIDEC and CP.flags & HondaFlags.HYBRID and CP.flags & HondaFlags.HAS_ALL_DOOR_STATES
    assert not CP.flags & (HondaFlags.BOSCH | HondaFlags.NIDEC_ALT_SCM_MESSAGES | HondaFlags.NIDEC_ALT_PCM_ACCEL)
    assert CP.transmissionType == structs.CarParams.TransmissionType.automatic
    assert [(c.safetyModel, c.safetyParam) for c in CP.safetyConfigs] == [(SafetyModel.hondaNidec, 0)]
    assert CP.openpilotLongitudinalControl and CP.pcmCruise
    assert CP.autoResumeSng and CP.minEnableSpeed == -1.
    assert DBC[CAR.HONDA_CLARITY] == {Bus.pt: 'honda_clarity_hybrid_2018_can_generated', Bus.radar: 'acura_ilx_2016_nidec'}

    # the 3 mph documented minimum is the Honda-wide global steering cutoff, not a platform minSteerSpeed
    assert CP.minSteerSpeed == 0. and CarControllerParams.STEER_GLOBAL_MIN_SPEED == 3. * CV.MPH_TO_MS

    pid = CP.lateralTuning.pid
    assert np.allclose([*pid.kpV, *pid.kiV], [STOCK.kp_v, STOCK.ki_v]) and len(pid.kpV) == len(pid.kiV) == 1
    assert CarControllerParams(CP).STEER_MAX == STOCK.steer_max

  def test_torque_metadata_substitute(self):
    params = get_torque_params()
    assert params[str(CAR.HONDA_CLARITY)] == params[str(CAR.HONDA_CIVIC)]

  def test_docs_single_community_entry(self):
    assert CAR.HONDA_CLARITY.config.car_docs == []
    docs = [d.name for platform in EXTRA for d in platform.config.car_docs if "Clarity" in d.name]
    assert docs == ["Honda Clarity 2018-21"]

  def test_passive_until_qualified(self):
    for is_release in (True, False):
      assert clarity_params(clarity_fw(), is_release).dashcamOnly

    with mock.patch.object(honda_interface, "CLARITY_PASSIVE", False):
      assert not clarity_params(clarity_fw()).dashcamOnly
      for eps in (MOD_2X.eps_fw[0], MOD_3X.eps_fw[0], UNKNOWN_EPS_FW, None):
        with self.subTest(eps=eps):
          assert clarity_params(clarity_fw(eps=eps)).dashcamOnly


class TestHondaClarityFirmware(unittest.TestCase):
  def test_exact_stock_match(self):
    meter = CarFw(ecu=Ecu.combinationMeter, fwVersion=COMBINATION_METER_FW[0], address=0x18da60f1, brand='honda', logging=True)
    for fw in (clarity_fw(), clarity_fw(extra=(meter,))):
      assert match_fw_to_car(fw, "", log=False) == (True, {CAR.HONDA_CLARITY})
    assert clarity_stock_eps(clarity_fw())

  def test_non_stock_eps_identified_but_not_stock(self):
    # EPS is excluded from fuzzy matching, so a platform match says nothing about the rack
    for eps in (MOD_2X.eps_fw[0], MOD_3X.eps_fw[0], UNKNOWN_EPS_FW, None):
      with self.subTest(eps=eps):
        fw = clarity_fw(eps=eps)
        assert match_fw_to_car(fw, "", log=False) == (False, {CAR.HONDA_CLARITY})
        assert not clarity_stock_eps(fw)

  def test_conflicting_firmware_unmatched(self):
    vsa = (Ecu.vsa, 0x18da28f1, None)
    owners = Counter(v for ecus in FW_VERSIONS.values() for v in ecus.get(vsa, []))
    other_vsa = next(v for car, ecus in FW_VERSIONS.items() if car != CAR.HONDA_CLARITY for v in ecus.get(vsa, []) if owners[v] == 1)
    assert match_fw_to_car(clarity_fw(vsa=other_vsa), "", log=False) == (True, set())

  def test_logging_responses_ignored(self):
    alt_eps = CarFw(ecu=Ecu.eps, fwVersion=MOD_2X.eps_fw[0], address=0x18da30f1, brand='honda', logging=True)
    assert clarity_stock_eps(clarity_fw(extra=(alt_eps,)))
    assert not clarity_stock_eps(clarity_fw(eps=None, extra=(alt_eps,)))

  def test_database_records(self):
    ecus = FW_VERSIONS[CAR.HONDA_CLARITY]
    assert (Ecu.combinationMeter, 0x18da60f1, None) in FW_QUERY_CONFIG.extra_ecus
    assert {e[0] for e in ecus} == {Ecu.shiftByWire, Ecu.vsa, Ecu.eps, Ecu.srs, Ecu.gateway}
    assert ecus[(Ecu.eps, 0x18da30f1, None)] == list(STOCK.eps_fw)

    # the 3x identifier cannot pass the firmware format check, so modified racks stay offline evidence only
    regex = FW_QUERY_CONFIG.fw_version_regex
    assert [re.fullmatch(regex, p.eps_fw[0]) is not None for p in PROFILES] == [True, True, False]

  def test_cached_params_match_cold(self):
    for eps in (STOCK.eps_fw[0], MOD_2X.eps_fw[0], MOD_3X.eps_fw[0]):
      with self.subTest(eps=eps), mock.patch.object(honda_interface, "CLARITY_PASSIVE", False):
        CP = clarity_params(clarity_fw(eps=eps))
        CP.carFw = clarity_fw(eps=eps)
        with structs.CarParams.from_bytes(CP.to_bytes()) as cached:
          assert clarity_params(list(cached.carFw)).dashcamOnly == CP.dashcamOnly == (eps != STOCK.eps_fw[0])


class TestHondaClarityEps(unittest.TestCase):
  def test_legacy_profiles(self):
    assert "3078dc916fcfb0b283f535427a63922da0f757d4" in LEGACY_SOURCE
    cases = {
      STOCK: {0.: 0, -0.5: 1280, -1.: 2560, -2.: 2560, 1.: -2560},
      MOD_2X: {0.: 0, -0.25: 2560, -0.5: 2986, -1.: 3840, -3.: 3840, 0.5: -2986},
      MOD_3X: {0.: 0, -1 / 6: 2560, -0.5: 3072, -1.: 3840, -3.: 3840, 0.5: -3072},
    }
    for profile, expected in cases.items():
      with self.subTest(profile=profile.name):
        assert {t: profile.apply_torque(t) for t in expected} == expected
        assert all(abs(profile.apply_torque(t) + profile.apply_torque(-t)) <= 1 for t in np.linspace(-1.5, 1.5, 301))

  def test_legacy_classification_contrast(self):
    # the legacy punctuation rule treated unknown or missing EPS firmware as stock, the port does not
    for eps, legacy in ((STOCK.eps_fw[0], STOCK), (MOD_2X.eps_fw[0], MOD_2X), (MOD_3X.eps_fw[0], MOD_3X),
                        (UNKNOWN_EPS_FW, STOCK), (None, STOCK)):
      with self.subTest(eps=eps):
        assert legacy_eps_profile([eps] if eps else []) == legacy
        assert clarity_stock_eps(clarity_fw(eps=eps)) == (eps == STOCK.eps_fw[0])

  def test_stock_torque_matches_legacy(self):
    CP = clarity_params(clarity_fw())
    CI = interfaces[CAR.HONDA_CLARITY](CP)
    parser = CANParser(DBC[CAR.HONDA_CLARITY][Bus.pt], [], CanBus(CP).lkas)
    steering = parser.vl["STEERING_CONTROL"]

    targets = np.concatenate([np.linspace(0., 1.3, 40), np.linspace(1.3, -1.3, 150), np.linspace(-1.3, 0., 40), np.zeros(20)])
    last_torque, now_nanos, diffs = 0., 0, []
    for target in targets:
      CC = structs.CarControl()
      CC.enabled = CC.latActive = True
      CC.actuators.torque = float(target)
      CI.update([])
      _, can_sends = CI.apply(CC.as_reader(), now_nanos)
      assert parser.update([(now_nanos, can_sends)]) == {0xE4}

      last_torque = rate_limit(float(target), last_torque, -CarControllerParams.STEER_DELTA_DOWN * DT_CTRL,
                               CarControllerParams.STEER_DELTA_UP * DT_CTRL)
      expected = STOCK.apply_torque(last_torque)
      assert np.sign(steering["STEER_TORQUE"]) == np.sign(expected)
      diffs.append(steering["STEER_TORQUE"] - expected)
      now_nanos += int(DT_CTRL * 1e9)

    # identical math; float rounding at integer boundaries can differ by one count
    assert max(abs(d) for d in diffs) <= 1
    assert {round(d) for d in diffs[-20:]} == {0} and steering["STEER_TORQUE"] == 0
    assert STOCK.apply_torque(-1.3) == 2560 and -1.3 in targets


def nidec_params(car):
  fingerprint = gen_empty_fingerprint()
  fingerprint[0] = {0x184: 8, 0x1A3: 8} if car == CAR.HONDA_CLARITY else {}
  return interfaces[car].get_params(car, fingerprint, clarity_fw() if car == CAR.HONDA_CLARITY else [], False, False, False)


class TestHondaClarityHybrid(unittest.TestCase):
  def car_state(self, car, frames):
    CP = nidec_params(car)
    CI = interfaces[car](CP)
    packer = CANPacker(DBC[car][Bus.pt])
    CAN = CanBus(CP)
    msgs = [packer.make_can_msg(name, CAN.camera if name == "BRAKE_COMMAND" else CAN.pt, values) for name, values in frames]
    CI.update([])  # parsers register messages lazily on first access
    return CI.update([(10_000_000, msgs)])

  def test_brake_hold_source(self):
    for car, expected in ((CAR.HONDA_CLARITY, (True, False)), (CAR.HONDA_CIVIC, (False, True))):
      with self.subTest(car=car):
        hybrid = self.car_state(car, [("BRAKE_HOLD_HYBRID_ALT", {"BRAKE_HOLD_ACTIVE": 1})]).brakeHoldActive
        vsa = self.car_state(car, [("VSA_STATUS", {"BRAKE_HOLD_ACTIVE": 1})]).brakeHoldActive
        assert (hybrid, vsa) == expected

  def test_stock_aeb_source(self):
    cases = (({"AEB_REQ_1": 1, "COMPUTER_BRAKE_HYBRID": 100}, (True, False)),
             ({"AEB_REQ_1": 1, "COMPUTER_BRAKE": 100}, (True, True)),
             ({"AEB_REQ_1": 1}, (False, False)),
             ({"COMPUTER_BRAKE_HYBRID": 100, "COMPUTER_BRAKE": 100}, (False, False)))
    for values, expected in cases:
      with self.subTest(values=values):
        got = tuple(self.car_state(car, [("BRAKE_COMMAND", values)]).stockAeb for car in (CAR.HONDA_CLARITY, CAR.HONDA_CIVIC))
        assert got == expected

  def test_brake_command_layout(self):
    # bit positions computed by hand from the DBC: COMPUTER_BRAKE 7|10@0, BRAKE_PUMP_REQUEST 8|1,
    # BRAKE_PUMP_REQUEST_HYBRID 11|1, COMPUTER_BRAKE_HYBRID 55|10@0
    packer = CANPacker(DBC[CAR.HONDA_CLARITY][Bus.pt])
    CAN = CanBus(nidec_params(CAR.HONDA_CLARITY))
    stock = {"CHIME": 0}
    for hybrid in (False, True):
      for brake, pump in ((0, False), (1, True), (200, True), (255, False)):
        with self.subTest(hybrid=hybrid, brake=brake, pump=pump):
          d = hondacan.create_brake_command(packer, CAN, brake, pump, True, False, False, stock, hybrid)[1]
          standard = ((d[0] << 2) | (d[1] >> 6), d[1] & 0x1)
          hybrid_fields = ((d[6] << 2) | (d[7] >> 6), (d[1] >> 3) & 0x1)
          assert (hybrid_fields if hybrid else standard) == (brake, pump)
          assert (standard if hybrid else hybrid_fields) == (0, 0)
          assert ((d[2] >> 0) & 1, (d[4] >> 7) & 1) == (int(brake > 0), int(brake > 0))  # COMPUTER_BRAKE_REQUEST, BRAKE_LIGHTS

  def test_controller_brakes_with_hybrid_layout(self):
    for car in (CAR.HONDA_CLARITY, CAR.HONDA_CIVIC):
      with self.subTest(car=car):
        CP = nidec_params(car)
        CI = interfaces[car](CP)
        parser = CANParser(DBC[car][Bus.pt], [], CanBus(CP).pt)
        brake = parser.vl["BRAKE_COMMAND"]
        seen = []
        for frame in range(100):
          CC = structs.CarControl()
          CC.enabled = CC.longActive = True
          CC.actuators.accel = -3.0
          CI.update([])
          _, can_sends = CI.apply(CC.as_reader(), frame * 10_000_000)
          if 0x1FA in parser.update([(frame * 10_000_000, can_sends)]):
            seen.append((brake["COMPUTER_BRAKE"], brake["COMPUTER_BRAKE_HYBRID"], brake["BRAKE_PUMP_REQUEST"],
                         brake["BRAKE_PUMP_REQUEST_HYBRID"]))
        assert len(seen) == 50
        applied = [s for s in seen if max(s[:2]) > 0]
        assert len(applied) > 0
        if car == CAR.HONDA_CLARITY:
          assert all(s[0] == 0 and s[2] == 0 and s[3] == 1 for s in applied)
        else:
          assert all(s[1] == 0 and s[3] == 0 for s in applied)

  def test_release_requires_hybrid_brake_safety(self):
    # Nidec safety limits COMPUTER_BRAKE (bytes 0-1) while the Clarity brakes through COMPUTER_BRAKE_HYBRID (bytes 6-7),
    # so the port must stay passive until the safety mode enforces the hybrid layout (Clarity 1.0 upgrade plan, T020-T022)
    hybrid_flag = getattr(HondaSafetyFlags, "NIDEC_HYBRID_BRAKE", 0)
    with mock.patch.object(honda_interface, "CLARITY_PASSIVE", False):
      param = clarity_params(clarity_fw()).safetyConfigs[0].safetyParam
    assert honda_interface.CLARITY_PASSIVE or (hybrid_flag and param & hybrid_flag)
