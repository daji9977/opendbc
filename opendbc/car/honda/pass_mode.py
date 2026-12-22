from enum import IntEnum

from opendbc.car import structs

ButtonType = structs.CarState.ButtonEvent.Type

# Bounds from the owner's Clarity route (6 segments, comma four, see the Clarity 1.0 upgrade evidence T017):
# - the PCM dropped ACC between 10 ms before and 49 ms after the regen stage rise was observed
# - the PCM engaged 69-81 ms after a SET release (190-310 ms after the press)
HANDOVER_WINDOW_NS = 100_000_000  # a PCM drop this close before a paddle rise belongs to it
CANCEL_ACK_TIMEOUT_NS = 500_000_000  # the PCM must acknowledge a requested cancel within this, else fault
ENGAGE_INTENT_WINDOW_NS = 500_000_000  # a PCM engagement must follow a SET/RES button event within this


class PassModeState(IntEnum):
  OFF = 0
  ATTRIBUTING = 1  # PCM dropped while engaged, waiting briefly for the paddle that likely caused it
  PENDING = 2  # driver requested manual longitudinal control, PCM cancel requested and not yet acknowledged
  CONFIRMED = 3  # PCM off, driver controls speed, lateral continues through the normal gates
  FAULT = 4  # handover failed or contradicted itself, fail closed until a full disengagement


class PassMode:
  """Honda Clarity Pass Mode transition owner.

  CarState.update observes fresh CAN samples, card finalizes once per cycle with openpilot's engagement and
  panda authority, and CarController reads hold/cancel_request. Driver takeover always wins.
  """

  def __init__(self):
    self.state = PassModeState.OFF
    self.regen_rise = False
    self.now_nanos = 0
    self.pcm_prev: bool | None = None
    self.pcm_off_nanos: int | None = None
    self.engage_intent_nanos: int | None = None
    self.request_nanos = 0

  @property
  def hold(self) -> bool:
    return self.state != PassModeState.OFF

  @property
  def cancel_request(self) -> bool:
    return self.state == PassModeState.PENDING

  def observe(self, regen_rise: bool, now_nanos: int) -> None:
    self.regen_rise = regen_rise
    self.now_nanos = now_nanos

  def finalize(self, CS: structs.CarState, enabled: bool, controls_allowed: bool) -> None:
    now = self.now_nanos
    pcm = CS.cruiseState.enabled
    pcm_rise = self.pcm_prev is False and pcm
    pcm_fall = self.pcm_prev is True and not pcm
    self.pcm_prev = pcm
    if pcm_fall:
      self.pcm_off_nanos = now

    # capnp enums compare equal to their values but do not hash like them, so no sets here
    if any(be.type in (ButtonType.accelCruise, ButtonType.decelCruise) for be in CS.buttonEvents):
      self.engage_intent_nanos = now
    request = self.regen_rise or any(be.type == ButtonType.lkas and be.pressed for be in CS.buttonEvents)
    cancel = any(be.type == ButtonType.cancel for be in CS.buttonEvents)
    takeover = CS.brakePressed or cancel or not CS.cruiseState.available or not CS.canValid

    prev_state = self.state
    if self.state == PassModeState.FAULT:
      if not enabled and not pcm:
        self.state = PassModeState.OFF
    elif takeover or not enabled or not controls_allowed:
      self.state = PassModeState.OFF
    elif self.state == PassModeState.OFF:
      if request and pcm:
        self.state, self.request_nanos = PassModeState.PENDING, now
      elif request and pcm_fall:
        self.state = PassModeState.CONFIRMED
      elif pcm_fall:
        self.state = PassModeState.ATTRIBUTING
    elif self.state == PassModeState.ATTRIBUTING:
      if request:
        self.state = PassModeState.CONFIRMED
      elif pcm or self.pcm_off_nanos is None or now - self.pcm_off_nanos > HANDOVER_WINDOW_NS:
        # unrelated PCM change, stock handling resumes
        self.state = PassModeState.OFF
    elif self.state == PassModeState.PENDING:
      if not pcm:
        self.state = PassModeState.CONFIRMED
      elif now - self.request_nanos > CANCEL_ACK_TIMEOUT_NS:
        self.state = PassModeState.FAULT
    elif self.state == PassModeState.CONFIRMED and pcm:
      fresh = pcm_rise and self.engage_intent_nanos is not None and now - self.engage_intent_nanos <= ENGAGE_INTENT_WINDOW_NS
      self.state = PassModeState.OFF if fresh else PassModeState.FAULT

    if prev_state == PassModeState.OFF and self.hold:
      # only SET/RES events during the hold may attribute a later PCM engagement
      self.engage_intent_nanos = None

    CS.passMode = self.state in (PassModeState.ATTRIBUTING, PassModeState.PENDING, PassModeState.CONFIRMED)
    CS.passModeFault = self.state == PassModeState.FAULT
