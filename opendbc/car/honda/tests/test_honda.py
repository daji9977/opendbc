import re
import unittest
from collections import Counter
from typing import cast
from unittest import mock

import numpy as np

from opendbc.can import CANPacker
from opendbc.can.parser import CANParser
from opendbc.car import DT_CTRL, Bus, car_helpers, gen_empty_fingerprint, rate_limit, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.extra_cars import CAR as EXTRA
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.honda import interface as honda_interface
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda import hondacan
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.interface import clarity_eps_3x, clarity_stock_eps
from opendbc.car.honda.pass_mode import CANCEL_ACK_TIMEOUT_NS, ENGAGE_INTENT_WINDOW_NS, HANDOVER_WINDOW_NS, PassMode, PassModeState
from opendbc.car.honda.tests.clarity_eps_profiles import COMBINATION_METER_FW, LEGACY_SOURCE, MOD_2X, MOD_3X, PROFILES, STOCK, \
                                                         legacy_eps_profile
from opendbc.car.honda.values import CAR, CLARITY_EPS_3X_FW, DBC, FW_QUERY_CONFIG, CarControllerParams, HondaFlags, HondaSafetyFlags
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
    assert [(c.safetyModel, c.safetyParam) for c in CP.safetyConfigs] == [(SafetyModel.hondaNidec, HondaSafetyFlags.NIDEC_HYBRID)]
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

  def test_release_policy(self):
    # stock and the exact 3x EPS firmware are released; 2x, unknown or missing EPS firmware stay in dashcam mode
    for is_release in (True, False):
      for eps, dashcam in ((STOCK.eps_fw[0], False), (MOD_3X.eps_fw[0], False), (MOD_2X.eps_fw[0], True), (UNKNOWN_EPS_FW, True),
                           (None, True)):
        with self.subTest(is_release=is_release, eps=eps):
          assert clarity_params(clarity_fw(eps=eps), is_release).dashcamOnly == dashcam

    # kill switch
    with mock.patch.object(honda_interface, "CLARITY_PASSIVE", True):
      for eps in (STOCK.eps_fw[0], MOD_3X.eps_fw[0]):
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
        assert clarity_eps_3x(fw) == (eps == MOD_3X.eps_fw[0])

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

    # the 3x identifier cannot pass the firmware format check, so the 3x rack is recognized by its exact response instead
    regex = FW_QUERY_CONFIG.fw_version_regex
    assert [re.fullmatch(regex, p.eps_fw[0]) is not None for p in PROFILES] == [True, True, False]
    assert (CLARITY_EPS_3X_FW,) == MOD_3X.eps_fw

  def test_cached_params_match_cold(self):
    for eps in (STOCK.eps_fw[0], MOD_2X.eps_fw[0], MOD_3X.eps_fw[0]):
      with self.subTest(eps=eps), mock.patch.object(honda_interface, "CLARITY_PASSIVE", False):
        CP = clarity_params(clarity_fw(eps=eps))
        CP.carFw = clarity_fw(eps=eps)
        with structs.CarParams.from_bytes(CP.to_bytes()) as cached:
          cached_CP = clarity_params(list(cached.carFw))
          assert cached_CP.dashcamOnly == CP.dashcamOnly == (eps == MOD_2X.eps_fw[0])
          assert cached_CP.flags == CP.flags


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


def steering_frame(can_sends) -> tuple[int, int]:
  # decoded without the DBC: STEER_TORQUE 7|16@0- (bytes 0-1, big-endian, signed), STEER_TORQUE_REQUEST 23|1 (byte 2, bit 7)
  dat = next(dat for address, dat, _ in can_sends if address == 0xE4)
  return int.from_bytes(dat[0:2], 'big', signed=True), dat[2] >> 7


def eps_fw(version: bytes, logging: bool = False, bus: int = 0):
  return CarFw(ecu=Ecu.eps, fwVersion=version, address=0x18da30f1, brand='honda', bus=bus, logging=logging)


class TestHondaClarityEps3x(unittest.TestCase):
  KNOT = 0xA00 / 0x3C00  # normalized torque where the 3x map leaves the stock request range

  def test_identity(self):
    mod, stock, mod_2x = CLARITY_EPS_3X_FW, STOCK.eps_fw[0], MOD_2X.eps_fw[0]
    hardware_number = eps_fw(b'\x0c AB1C234567D                  ', logging=True, bus=1)  # alternate query, logged only
    cases = (  # EPS responses, recognized as 3x, dashcam only
      ((eps_fw(mod),), True, False),
      ((eps_fw(mod, bus=1), eps_fw(mod, bus=0), hardware_number), True, False),  # both buses, as on the owner's car
      ((eps_fw(mod), eps_fw(mod)), True, False),
      ((eps_fw(mod, logging=True), eps_fw(mod)), True, False),
      ((eps_fw(stock), eps_fw(mod)), False, True),
      ((eps_fw(mod), eps_fw(stock)), False, True),
      ((eps_fw(mod), eps_fw(mod_2x)), False, True),
      ((eps_fw(mod), eps_fw(mod_2x, logging=True)), True, True),  # any other modified response keeps the lockout
      ((eps_fw(mod, logging=True),), False, True),
      ((eps_fw(b'39990,TRW,A021\x00\x00'),), False, True),
      ((eps_fw(b'39990,TRW,A020\x00'),), False, True),
      ((eps_fw(b'39990,TRW,A020\x00\x00\x00'),), False, True),
      ((), False, True),
    )
    for i, (eps, is_3x, dashcam) in enumerate(cases):
      with self.subTest(case=i):
        car_fw = clarity_fw(eps=None, extra=eps)
        CP = clarity_params(car_fw)
        assert clarity_eps_3x(car_fw) == bool(CP.flags & HondaFlags.CLARITY_EPS_3X) == is_3x
        assert CP.dashcamOnly == dashcam

  def test_lockout_kept_for_other_hondas(self):
    for car in (CAR.HONDA_CIVIC, CAR.HONDA_ACCORD):
      for version in (CLARITY_EPS_3X_FW, MOD_2X.eps_fw[0]):
        with self.subTest(car=car, version=version):
          CP = interfaces[car].get_params(car, gen_empty_fingerprint(), [eps_fw(version)], False, False, False)
          assert CP.dashcamOnly and not CP.flags & HondaFlags.CLARITY_EPS_3X
          assert CarControllerParams(CP).STEER_LOOKUP_BP is None

  def test_startup_fresh_and_cached(self):
    # response layout recorded on the owner's car: 3x on both buses, a logged-only hardware number and a radar response
    car_fw = clarity_fw(eps=None, extra=(eps_fw(CLARITY_EPS_3X_FW, bus=1), eps_fw(CLARITY_EPS_3X_FW),
                                         eps_fw(b'\x0c AB1C234567D                  ', logging=True, bus=1),
                                         CarFw(ecu=Ecu.fwdRadar, fwVersion=b'36161-TRW-A040\x00\x00', address=0x18dab0f1,
                                               brand='honda', bus=1)))
    finger = gen_empty_fingerprint()
    finger[0] = {0x184: 8, 0x1A3: 8}
    vin = "1HGZC5F00JH000000"  # synthetic

    def start(cached_params):
      with mock.patch.multiple(car_helpers, get_vin=mock.DEFAULT, get_present_ecus=mock.DEFAULT,
                               get_fw_versions_ordered=mock.DEFAULT, can_fingerprint=mock.DEFAULT) as io:
        io['get_vin'].return_value = (0x18daf1f1, 1, vin)
        io['get_present_ecus'].return_value = set()
        io['get_fw_versions_ordered'].return_value = car_fw
        io['can_fingerprint'].return_value = (None, finger)
        CI = car_helpers.get_car(mock.Mock(), mock.Mock(), mock.Mock(), False, False, cached_params)
      CP = CI.CP
      assert (CP.carFingerprint, CP.fuzzyFingerprint, CP.dashcamOnly) == (CAR.HONDA_CLARITY, True, False)
      assert CP.flags & HondaFlags.CLARITY_EPS_3X and cast(CarController, CI.CC).params.STEER_MAX == 3840
      return CI, io['get_fw_versions_ordered'].called

    CI, queried = start(None)
    assert queried
    with structs.CarParams.from_bytes(CI.CP.to_bytes()) as cached:
      _, queried = start(cached)
    assert not queried

  def test_params(self):
    stock, mod = (clarity_params(clarity_fw(eps=eps)) for eps in (STOCK.eps_fw[0], MOD_3X.eps_fw[0]))
    assert mod.flags == stock.flags | HondaFlags.CLARITY_EPS_3X and not stock.flags & HondaFlags.CLARITY_EPS_3X
    assert not mod.dashcamOnly
    assert [(c.safetyModel, c.safetyParam) for c in mod.safetyConfigs] == [(SafetyModel.hondaNidec, HondaSafetyFlags.NIDEC_HYBRID)]

    # only the PID gains differ from the stock Clarity, as in the 0.10.2 fork
    pid, stock_pid = mod.lateralTuning.pid, stock.lateralTuning.pid
    assert np.allclose([*pid.kpV, *pid.kiV], [MOD_3X.kp_v, MOD_3X.ki_v]) and len(pid.kpV) == len(pid.kiV) == 1
    assert (list(pid.kpBP), list(pid.kiBP), pid.kf) == (list(stock_pid.kpBP), list(stock_pid.kiBP), stock_pid.kf)
    assert (mod.steerActuatorDelay, mod.steerLimitTimer, mod.minSteerSpeed) == (stock.steerActuatorDelay, stock.steerLimitTimer,
                                                                               stock.minSteerSpeed)

    params = CarControllerParams(mod)
    bp, v = list(MOD_3X.torque_bp), list(MOD_3X.torque_v)
    assert params.STEER_LOOKUP_BP == [-x for x in bp][1:][::-1] + bp
    assert params.STEER_LOOKUP_V == [-x for x in v][1:][::-1] + v
    assert params.STEER_MAX == MOD_3X.torque_v[-1] == 3840
    assert CarControllerParams(stock).STEER_LOOKUP_BP is None

  def test_request_map_matches_legacy(self):
    # pin the limited torque at zero, both knots and their neighbors, mid-range and saturation
    CI = interfaces[CAR.HONDA_CLARITY](clarity_params(clarity_fw(eps=MOD_3X.eps_fw[0])))
    controller = cast(CarController, CI.CC)
    points = (0., 1e-4, self.KNOT - 1e-6, self.KNOT, self.KNOT + 1e-6, 0.5, 1., 1.3)
    for torque in sorted({float(np.float32(p * sign)) for p in points for sign in (1, -1)}):
      with self.subTest(torque=torque):
        controller.last_torque = torque
        CC = structs.CarControl()
        CC.enabled = CC.latActive = True
        CC.actuators.torque = torque
        CI.update([])
        _, can_sends = CI.apply(CC.as_reader(), 0)
        assert steering_frame(can_sends) == (MOD_3X.apply_torque(torque), 1)
    assert MOD_3X.apply_torque(-self.KNOT) == 2560 and MOD_3X.apply_torque(-1.3) == 3840

  def test_trajectory_matches_legacy(self):
    # rate limit, reversals, saturation, inactive frames (zero torque from controlsd) and a restarted controller
    CP = clarity_params(clarity_fw(eps=MOD_3X.eps_fw[0]))
    sweep = np.concatenate([np.linspace(0., -1.3, 60), np.full(20, -1.3), np.linspace(-1.3, 1.3, 120), np.full(10, 1.3)])
    segments = ((sweep, True), (np.zeros(15), False), (np.full(40, 0.8), True), (np.linspace(0.8, 0., 30), True), (np.zeros(40), True))
    runs = []
    for _ in range(2):
      CI = interfaces[CAR.HONDA_CLARITY](CP)
      last_torque, now_nanos, sent = 0., 0, []
      for targets, active in segments:
        for target in targets:
          CC = structs.CarControl()
          CC.enabled = CC.latActive = active
          CC.actuators.torque = float(target)
          CC_reader = CC.as_reader()
          CI.update([])
          _, can_sends = CI.apply(CC_reader, now_nanos)
          last_torque = rate_limit(CC_reader.actuators.torque, last_torque, -CarControllerParams.STEER_DELTA_DOWN * DT_CTRL,
                                   CarControllerParams.STEER_DELTA_UP * DT_CTRL)
          sent.append(steering_frame(can_sends))
          assert sent[-1] == ((MOD_3X.apply_torque(last_torque), 1) if active else (0, 0))
          now_nanos += int(DT_CTRL * 1e9)
      runs.append(sent)

    assert runs[0] == runs[1]
    torques = [t for t, _ in runs[0]]
    assert min(torques) == -3840 and max(torques) == 3840 and runs[0][-1] == (0, 1)
    # the first reactivated frame resumes from the controller's ramped-down torque, as in the 0.10.2 fork
    reactivated = runs[0][len(sweep) + 15][0]
    assert reactivated < -2560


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

  def test_gas_releases_longitudinal_same_frame(self):
    # The panda blocks openpilot brake and PCM speed/gas from the frame it sees the accelerator, a frame or two before
    # carControl reflects the gas override: the Clarity releases them on that frame, other Nidecs keep upstream behavior
    for car in (CAR.HONDA_CLARITY, CAR.HONDA_CIVIC):
      for accel in (-3.0, 1.5):  # brake, PCM speed/gas
        for cancel in (False, True):
          with self.subTest(car=car, accel=accel, cancel=cancel):
            CP = nidec_params(car)
            CI, CAN, packer = interfaces[car](CP), CanBus(CP), CANPacker(DBC[car][Bus.pt])
            parser = CANParser(DBC[car][Bus.pt], [], CAN.pt)
            brake, hud, steer = parser.vl["BRAKE_COMMAND"], parser.vl["ACC_HUD"], parser.vl["STEERING_CONTROL"]
            CC = structs.CarControl()
            CC.enabled = CC.latActive = CC.longActive = True  # carControl still asks for longitudinal control
            CC.cruiseControl.cancel = cancel
            CC.actuators.accel, CC.actuators.torque = accel, 0.5
            CI.update([])
            demand: dict[bool, list[float]] = {False: [], True: []}
            for frame in range(60):
              gas, t = frame >= 40, frame * 10_000_000
              CI.update([(t, [packer.make_can_msg("POWERTRAIN_DATA", CAN.pt, {"PEDAL_GAS": 20 if gas else 0})])])
              assert CI.CS.out.gasPressed == gas
              _, can_sends = CI.apply(CC.as_reader(), t)
              updated = parser.update([(t, can_sends)])
              if 0x1FA in updated:
                demand[gas] += [brake[s] for s in ("COMPUTER_BRAKE", "COMPUTER_BRAKE_HYBRID", "BRAKE_PUMP_REQUEST",
                                                   "BRAKE_PUMP_REQUEST_HYBRID", "COMPUTER_BRAKE_REQUEST")]
                assert brake["CRUISE_CANCEL_CMD"] == cancel
              if 0x30C in updated:
                demand[gas] += [hud["PCM_SPEED"], hud["PCM_GAS"]]
                assert hud["ACC_ON"] == 1  # still engaged, as in an upstream gas override
              if 0xE4 in updated and frame > 0:
                assert steer["STEER_TORQUE"] != 0
            assert max(demand[False]) > 0
            # frame 40, the first with the accelerator, sends both a brake command and an ACC_HUD
            assert (max(demand[True]) == 0) == (car == CAR.HONDA_CLARITY)

  def test_release_requires_hybrid_brake_safety(self):
    # Nidec safety limits COMPUTER_BRAKE (bytes 0-1) while the Clarity brakes through COMPUTER_BRAKE_HYBRID (bytes 6-7):
    # a released Clarity must run the hybrid Nidec safety mode, other Nidecs must not
    hybrid_flag = getattr(HondaSafetyFlags, "NIDEC_HYBRID", 0)
    for eps in (STOCK.eps_fw[0], MOD_3X.eps_fw[0]):
      with self.subTest(eps=eps):
        CP = clarity_params(clarity_fw(eps=eps))
        assert CP.dashcamOnly or (hybrid_flag and CP.safetyConfigs[0].safetyParam & hybrid_flag)
    assert hybrid_flag and not nidec_params(CAR.HONDA_CIVIC).safetyConfigs[0].safetyParam & hybrid_flag


ButtonType = structs.CarState.ButtonEvent.Type
MS = 1_000_000


class PassModeSim:
  def __init__(self):
    self.pm = PassMode()
    self.t = 0

  def step(self, dt_ms=10, regen_rise=False, enabled=True, controls_allowed=True, pcm=True, available=True, brake=False,
           can_valid=True, buttons=()):
    self.t += dt_ms * MS
    self.pm.observe(regen_rise, self.t)
    CS = structs.CarState()
    CS.cruiseState.enabled, CS.cruiseState.available, CS.brakePressed, CS.canValid = pcm, available, brake, can_valid
    CS.buttonEvents = [structs.CarState.ButtonEvent(type=t, pressed=p) for t, p in buttons]
    self.pm.finalize(CS, enabled, controls_allowed)
    assert CS.passMode == (self.pm.state in (S.ATTRIBUTING, S.PENDING, S.CONFIRMED)) and CS.passModeFault == (self.pm.state == S.FAULT)
    return self.pm.state

  def engaged(self, n=5):
    for _ in range(n):
      self.step()
    return self

  def confirmed(self):
    self.engaged()
    assert self.step(regen_rise=True) == S.PENDING
    assert self.step(pcm=False) == S.CONFIRMED
    return self


S = PassModeState


class TestClarityPassModeTransitions(unittest.TestCase):
  def test_no_activation_without_authorized_session(self):
    sim = PassModeSim()
    assert sim.step(pcm=False, regen_rise=True) == S.OFF  # first sample seeds, no synthesized edge
    for kwargs in ({"enabled": False}, {"controls_allowed": False}):
      assert sim.step(regen_rise=True, **kwargs) == S.OFF
      assert sim.step(buttons=[(ButtonType.lkas, True)], **kwargs) == S.OFF

  def test_paddle_then_pcm_drop(self):
    sim = PassModeSim().engaged()
    assert sim.step(regen_rise=True) == S.PENDING and sim.pm.cancel_request
    assert sim.step(pcm=False) == S.CONFIRMED and not sim.pm.cancel_request

  def test_paddle_and_pcm_drop_same_sample(self):
    sim = PassModeSim().engaged()
    assert sim.step(regen_rise=True, pcm=False) == S.CONFIRMED and not sim.pm.cancel_request

  def test_pcm_drop_observed_before_paddle(self):
    # owner route: the PCM drop was seen one sample before the 50 Hz regen stage rise
    sim = PassModeSim().engaged()
    assert sim.step(pcm=False) == S.ATTRIBUTING
    assert sim.step(pcm=False, regen_rise=True) == S.CONFIRMED

    sim = PassModeSim().engaged()
    assert sim.step(pcm=False) == S.ATTRIBUTING
    for _ in range(int(HANDOVER_WINDOW_NS / MS / 10) - 1):
      assert sim.step(pcm=False) == S.ATTRIBUTING
    assert sim.step(pcm=False) == S.ATTRIBUTING
    assert sim.step(pcm=False) == S.OFF  # unrelated PCM loss, stock handling resumes
    assert sim.step(pcm=False, regen_rise=True) == S.OFF  # a stale drop is never adopted

  def test_lkas_activate_only(self):
    sim = PassModeSim().engaged()
    assert sim.step(buttons=[(ButtonType.lkas, True)]) == S.PENDING
    assert sim.step(buttons=[(ButtonType.lkas, False)]) == S.PENDING
    assert sim.step(pcm=False) == S.CONFIRMED
    for pressed in (True, False, True, False):
      assert sim.step(pcm=False, buttons=[(ButtonType.lkas, pressed)]) == S.CONFIRMED
      assert sim.step(pcm=False, regen_rise=True) == S.CONFIRMED

  def test_cancel_not_acknowledged_faults(self):
    sim = PassModeSim().engaged()
    assert sim.step(regen_rise=True) == S.PENDING
    for _ in range(int(CANCEL_ACK_TIMEOUT_NS / MS / 10)):
      assert sim.step() == S.PENDING and sim.pm.cancel_request
    assert sim.step() == S.FAULT and not sim.pm.cancel_request
    assert sim.step(pcm=False) == S.FAULT  # stays failed while openpilot is still engaged
    assert sim.step(enabled=False) == S.FAULT  # and while the PCM is still on
    assert sim.step(enabled=False, pcm=False) == S.OFF

  def test_driver_engagement_exits(self):
    for button in (ButtonType.decelCruise, ButtonType.accelCruise):
      sim = PassModeSim().confirmed()
      assert sim.step(pcm=False, buttons=[(button, True)]) == S.CONFIRMED
      assert sim.step(dt_ms=150, pcm=False, buttons=[(button, False)]) == S.CONFIRMED
      assert sim.step(dt_ms=80) == S.OFF and not sim.pm.cancel_request
      assert sim.step() == S.OFF  # no inherited hold or cancel on the next valid engagement

  def test_unattributed_pcm_engagement_faults(self):
    sim = PassModeSim().confirmed()
    assert sim.step() == S.FAULT  # uncommanded PCM-on

    sim = PassModeSim().confirmed()
    assert sim.step(pcm=False, buttons=[(ButtonType.decelCruise, False)]) == S.CONFIRMED
    assert sim.step(dt_ms=ENGAGE_INTENT_WINDOW_NS // MS + 10, pcm=False) == S.CONFIRMED
    assert sim.step() == S.FAULT  # stale button evidence

    sim = PassModeSim().engaged()
    assert sim.step(buttons=[(ButtonType.decelCruise, False)]) == S.OFF
    assert sim.step(regen_rise=True, pcm=False) == S.CONFIRMED
    assert sim.step() == S.FAULT  # button events from before the hold never count

  def test_takeover_wins(self):
    takeovers = ({"brake": True}, {"buttons": [(ButtonType.cancel, True)]}, {"available": False}, {"can_valid": False},
                 {"enabled": False}, {"controls_allowed": False})
    for takeover in takeovers:
      with self.subTest(takeover=takeover):
        assert PassModeSim().engaged().step(regen_rise=True, **takeover) == S.OFF
        assert PassModeSim().engaged().step(regen_rise=True, pcm=False, **takeover) == S.OFF
        assert PassModeSim().confirmed().step(pcm=False, **takeover) == S.OFF
        sim = PassModeSim().engaged()
        assert sim.step(pcm=False) == S.ATTRIBUTING
        assert sim.step(pcm=False, **takeover) == S.OFF
        sim = PassModeSim().engaged()
        assert sim.step(regen_rise=True) == S.PENDING
        assert sim.step(**takeover) == S.OFF and not sim.pm.cancel_request


class TestClarityPassModeCan(unittest.TestCase):
  def clarity(self):
    CP = clarity_params(clarity_fw())
    return CP, interfaces[CAR.HONDA_CLARITY](CP), CANPacker(DBC[CAR.HONDA_CLARITY][Bus.pt]), CanBus(CP)

  def test_regen_rise_detection(self):
    _, CI, packer, CAN = self.clarity()
    CI.update([])
    t = 0
    # (stage samples in one update, expected rise): first sample only seeds, engagement clears are not requests
    for stages, rise in (([3], False), ([3], False), ([0], False), ([0, 1], True), ([1, 2], True), ([2], False), ([4, 0], True),
                         ([0], False), ([2, 0], True)):
      t += 10 * MS
      msgs = [packer.make_can_msg("GEARBOX_AUTO", CAN.pt, {"REGEN_STAGE_SELECTION": s, "GEAR_SHIFTER": 8}) for s in stages]
      msgs.append(packer.make_can_msg("POWERTRAIN_DATA", CAN.pt, {"ACC_STATUS": 1}))
      CI.update([(t, msgs)])
      with self.subTest(stages=stages):
        assert CI.CS.pass_mode.regen_rise == rise and CI.CS.pass_mode.now_nanos == t

  def test_controller_hold_all_phases(self):
    for state in (S.PENDING, S.CONFIRMED, S.ATTRIBUTING, S.FAULT):
      for phase in range(10):
        with self.subTest(state=state, phase=phase):
          CP, CI, _, CAN = self.clarity()
          parser = CANParser(DBC[CAR.HONDA_CLARITY][Bus.pt], [], CAN.pt)
          brake, hud, steer = parser.vl["BRAKE_COMMAND"], parser.vl["ACC_HUD"], parser.vl["STEERING_CONTROL"]
          CC = structs.CarControl()
          CC.enabled = CC.latActive = CC.longActive = True
          CC.actuators.accel, CC.actuators.torque = -3.0, 0.5
          frame = 0
          for _ in range(40 + phase):  # brake before the hold starts
            CI.update([])
            CI.apply(CC.as_reader(), frame * 10 * MS)
            frame += 1
          CI.CS.pass_mode.state = state
          sent = set()
          for _ in range(10):
            CI.update([])
            _, can_sends = CI.apply(CC.as_reader(), frame * 10 * MS)  # carControl still asks for braking
            updated = parser.update([(frame * 10 * MS, can_sends)])
            if 0x1FA in updated:
              sent.add("brake")
              assert brake["COMPUTER_BRAKE_HYBRID"] == brake["COMPUTER_BRAKE"] == 0
              assert brake["BRAKE_PUMP_REQUEST_HYBRID"] == brake["COMPUTER_BRAKE_REQUEST"] == brake["BRAKE_LIGHTS"] == 0
              assert brake["CRUISE_CANCEL_CMD"] == int(state == S.PENDING)
            if 0x30C in updated:
              sent.add("hud")
              assert hud["PCM_GAS"] == hud["PCM_SPEED"] == hud["ACC_ON"] == 0
            if 0xE4 in updated:
              assert steer["STEER_TORQUE"] != 0  # lateral continues through the normal gates
            frame += 1
          assert sent == {"brake", "hud"}
