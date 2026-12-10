"""
Hydroelectric power plant control system (single Francis/Kaplan-style unit)

Contains:
  1. PlantModel   - simplified physics: reservoir, penstock flow, turbine, generator, bearing temperature
  2. PID          - controller with anti-windup and output clamping
  3. Protection   - trip logic (overspeed, low level, bearing temp, vibration) with alarm levels
  4. UnitController - state machine: STOPPED -> STARTING -> SYNCING -> ONLINE -> STOPPING / TRIPPED
  5. run_scenario - demo: start, synchronise, load changes, fault, trip, reset

Replace PlantModel with real I/O (Modbus, OPC UA, PLC tags) to use the controller on hardware.
The controller only talks to the plant through `Sensors` (inputs) and `Commands` (outputs).

IMPORTANT: this is a teaching/simulation reference. Real plants need certified PLC/protection
relays, hardwired emergency stops, and independent overspeed protection.
"""
from dataclasses import dataclass
from enum import Enum, auto
import math

G = 9.81
RHO = 1000.0


# ----------------------------------------------------------------------------
# Interfaces between controller and plant
# ----------------------------------------------------------------------------
@dataclass
class Sensors:
    speed_pu: float          # generator speed, per unit (1.0 = 50 Hz)
    power_mw: float          # active power
    reservoir_level_m: float
    gate_pos: float          # wicket gate position 0..1
    bearing_temp_c: float
    vibration_mm_s: float
    breaker_closed: bool


@dataclass
class Commands:
    gate_target: float = 0.0     # 0..1
    gate_rate: float = 0.02      # allowed change per second
    close_breaker: bool = False


# ----------------------------------------------------------------------------
# Plant simulation
# ----------------------------------------------------------------------------
class PlantModel:
    RATED_MW = 10.0
    TAIL_LEVEL = 900.0           # m
    ETA = 0.90
    Q_MAX = 12.5                 # m3/s at full gate and nominal head
    H_NOMINAL = 100.0
    INERTIA_H = 3.0              # s
    RESERVOIR_AREA = 2.0e6       # m2
    INFLOW = 9.0                 # m3/s

    def __init__(self):
        self.level = 1000.0
        self.speed = 0.0
        self.gate = 0.0
        self.power_mw = 0.0
        self.bearing_temp = 35.0
        self.vibration = 0.5
        self.breaker = False
        self.fault_temp_offset = 0.0      # inject faults for testing
        self.fault_vibration = 0.0

    def head(self):
        return max(self.level - self.TAIL_LEVEL - 2.0, 1.0)  # 2 m penstock loss

    def step(self, cmd: Commands, dt: float):
        # wicket gate servo with rate limit
        err = cmd.gate_target - self.gate
        max_move = cmd.gate_rate * dt
        self.gate += max(-max_move, min(max_move, err))
        self.gate = max(0.0, min(1.0, self.gate))

        # flow and mechanical power
        H = self.head()
        q = self.Q_MAX * self.gate * math.sqrt(H / self.H_NOMINAL)
        pm_mw = self.ETA * RHO * G * q * H / 1e6
        pm_pu = pm_mw / self.RATED_MW

        # reservoir
        self.level += (self.INFLOW - q) * dt / self.RESERVOIR_AREA

        # breaker
        if cmd.close_breaker and not self.breaker and abs(self.speed - 1.0) < 0.01:
            self.breaker = True
        if not cmd.close_breaker:
            self.breaker = False

        if self.breaker:
            # connected to a stiff grid: speed is held at 1.0, power follows turbine
            self.speed = 1.0
            self.power_mw = max(pm_mw - 0.03 * self.RATED_MW, 0.0)
        else:
            tm = pm_pu / max(self.speed, 0.2)
            tl = 0.03 * self.speed
            self.speed = max(self.speed + (tm - tl) / (2 * self.INERTIA_H) * dt, 0.0)
            self.power_mw = 0.0

        # bearing temperature (first-order) and vibration
        target = 35.0 + 15.0 * self.speed ** 2 + 10.0 * self.power_mw / self.RATED_MW + self.fault_temp_offset
        self.bearing_temp += (target - self.bearing_temp) / 120.0 * dt
        self.vibration = 0.5 + 1.5 * self.speed ** 2 + self.fault_vibration

    def sensors(self) -> Sensors:
        return Sensors(self.speed, self.power_mw, self.level, self.gate,
                       self.bearing_temp, self.vibration, self.breaker)


# ----------------------------------------------------------------------------
# PID controller
# ----------------------------------------------------------------------------
class PID:
    def __init__(self, kp, ki, kd=0.0, out_min=0.0, out_max=1.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self.integral = 0.0
        self.prev_err = None

    def reset(self, integral=0.0):
        self.integral = integral
        self.prev_err = None

    def update(self, setpoint, measurement, dt):
        err = setpoint - measurement
        deriv = 0.0 if self.prev_err is None else (err - self.prev_err) / dt
        self.prev_err = err
        unsat = self.kp * err + self.integral + self.kd * deriv
        out = max(self.out_min, min(self.out_max, unsat))
        # anti-windup: only integrate if not saturated, or if error pushes back
        if out == unsat or (unsat > self.out_max and err < 0) or (unsat < self.out_min and err > 0):
            self.integral += self.ki * err * dt
        return out


# ----------------------------------------------------------------------------
# Protection
# ----------------------------------------------------------------------------
class Protection:
    OVERSPEED_ALARM = 1.10
    OVERSPEED_TRIP = 1.15
    LEVEL_LOW_ALARM = 996.0
    LEVEL_LOW_TRIP = 994.0
    BEARING_ALARM_C = 70.0
    BEARING_TRIP_C = 85.0
    VIB_ALARM = 5.0
    VIB_TRIP = 8.0

    def __init__(self):
        self.alarms = set()

    def check(self, s: Sensors):
        """Returns (trip_reason or None). Updates self.alarms."""
        self.alarms.clear()
        if s.speed_pu > self.OVERSPEED_ALARM:
            self.alarms.add("OVERSPEED")
        if s.reservoir_level_m < self.LEVEL_LOW_ALARM:
            self.alarms.add("LOW_LEVEL")
        if s.bearing_temp_c > self.BEARING_ALARM_C:
            self.alarms.add("BEARING_TEMP_HIGH")
        if s.vibration_mm_s > self.VIB_ALARM:
            self.alarms.add("VIBRATION_HIGH")

        if s.speed_pu > self.OVERSPEED_TRIP:
            return "OVERSPEED_TRIP"
        if s.reservoir_level_m < self.LEVEL_LOW_TRIP:
            return "LOW_LEVEL_TRIP"
        if s.bearing_temp_c > self.BEARING_TRIP_C:
            return "BEARING_TEMP_TRIP"
        if s.vibration_mm_s > self.VIB_TRIP:
            return "VIBRATION_TRIP"
        return None


# ----------------------------------------------------------------------------
# Unit state machine
# ----------------------------------------------------------------------------
class State(Enum):
    STOPPED = auto()
    STARTING = auto()     # accelerate to rated speed under speed governor
    SYNCING = auto()      # hold speed, wait for sync window, close breaker
    ONLINE = auto()       # power control
    STOPPING = auto()     # unload, open breaker, close gate
    TRIPPED = auto()      # emergency closure, needs operator reset


class UnitController:
    SPEED_RAMP_PU_PER_S = 0.01
    LOAD_RAMP_MW_PER_S = 0.1
    SYNC_WINDOW_PU = 0.002
    SYNC_HOLD_S = 5.0
    GATE_RATE_NORMAL = 0.02
    GATE_RATE_EMERGENCY = 0.10     # 10 s full closure

    def __init__(self, rated_mw=10.0):
        self.rated_mw = rated_mw
        self.state = State.STOPPED
        self.protection = Protection()
        self.speed_pid = PID(kp=1.5, ki=0.15, out_min=0.0, out_max=1.0)
        self.power_pid = PID(kp=0.02, ki=0.01, out_min=0.0, out_max=1.0)
        self.speed_ref = 0.0
        self.power_ref_mw = 0.0
        self.power_demand_mw = 0.0     # operator setpoint
        self.sync_timer = 0.0
        self.trip_reason = None
        self.start_cmd = False
        self.stop_cmd = False
        self.reset_cmd = False
        self.log = []

    # operator commands
    def start(self): self.start_cmd = True
    def stop(self): self.stop_cmd = True
    def reset(self): self.reset_cmd = True
    def set_power(self, mw): self.power_demand_mw = max(0.0, min(mw, self.rated_mw))

    def _event(self, t, text):
        self.log.append((t, text))
        print(f"[{t:7.1f}s] {text}")

    def _goto(self, t, new_state, why=""):
        self._event(t, f"{self.state.name} -> {new_state.name} {why}".strip())
        self.state = new_state

    def update(self, t, s: Sensors, dt) -> Commands:
        cmd = Commands(gate_target=s.gate_pos, gate_rate=self.GATE_RATE_NORMAL,
                       close_breaker=s.breaker_closed)

        # protection runs in every state except stopped
        trip = self.protection.check(s)
        if trip and self.state not in (State.TRIPPED, State.STOPPED):
            self.trip_reason = trip
            self._goto(t, State.TRIPPED, f"({trip})")

        if self.state == State.STOPPED:
            cmd.gate_target, cmd.close_breaker = 0.0, False
            if self.start_cmd:
                self.start_cmd = False
                if trip:
                    self._event(t, f"START refused: {trip}")
                elif "LOW_LEVEL" in self.protection.alarms:
                    self._event(t, "START refused: reservoir level low")
                else:
                    self.speed_ref = 0.0
                    self.speed_pid.reset()
                    self._goto(t, State.STARTING)

        elif self.state == State.STARTING:
            self.speed_ref = min(self.speed_ref + self.SPEED_RAMP_PU_PER_S * dt, 1.0)
            cmd.gate_target = self.speed_pid.update(self.speed_ref, s.speed_pu, dt)
            cmd.close_breaker = False
            if self.speed_ref >= 1.0 and abs(s.speed_pu - 1.0) < 0.02:
                self.sync_timer = 0.0
                self._goto(t, State.SYNCING)
            if self.stop_cmd:
                self.stop_cmd = False
                self._goto(t, State.STOPPING)

        elif self.state == State.SYNCING:
            cmd.gate_target = self.speed_pid.update(1.0, s.speed_pu, dt)
            if abs(s.speed_pu - 1.0) < self.SYNC_WINDOW_PU:
                self.sync_timer += dt
            else:
                self.sync_timer = 0.0
            if self.sync_timer >= self.SYNC_HOLD_S:
                cmd.close_breaker = True
            if s.breaker_closed:
                self.power_ref_mw = 0.0
                # bumpless transfer: start power PID at current gate position
                self.power_pid.reset(integral=s.gate_pos)
                self._goto(t, State.ONLINE, "(breaker closed)")
            if self.stop_cmd:
                self.stop_cmd = False
                self._goto(t, State.STOPPING)

        elif self.state == State.ONLINE:
            # ramp power reference towards demand
            step = self.LOAD_RAMP_MW_PER_S * dt
            diff = self.power_demand_mw - self.power_ref_mw
            self.power_ref_mw += max(-step, min(step, diff))
            cmd.close_breaker = True
            # feedforward from reference + PID trim
            cmd.gate_target = self.power_pid.update(self.power_ref_mw, s.power_mw, dt)
            if self.stop_cmd:
                self.stop_cmd = False
                self.power_demand_mw = 0.0
                self._goto(t, State.STOPPING)

        elif self.state == State.STOPPING:
            # unload first, then open breaker, then close gate
            if s.breaker_closed and s.power_mw > 0.3:
                self.power_ref_mw = max(self.power_ref_mw - self.LOAD_RAMP_MW_PER_S * 2 * dt, 0.0)
                cmd.gate_target = self.power_pid.update(self.power_ref_mw, s.power_mw, dt)
                cmd.close_breaker = True
            else:
                cmd.close_breaker = False
                cmd.gate_target = 0.0
                if s.gate_pos < 0.01 and s.speed_pu < 0.05:
                    self._goto(t, State.STOPPED)

        elif self.state == State.TRIPPED:
            cmd.close_breaker = False        # open breaker immediately
            cmd.gate_target = 0.0
            cmd.gate_rate = self.GATE_RATE_EMERGENCY
            if self.reset_cmd:
                self.reset_cmd = False
                if self.protection.check(s) is None:
                    self.trip_reason = None
                    self._goto(t, State.STOPPED, "(trip reset)")
                else:
                    self._event(t, "RESET refused: trip condition still present")

        return cmd


# ----------------------------------------------------------------------------
# Demo scenario
# ----------------------------------------------------------------------------
def run_scenario():
    dt = 0.1
    plant = PlantModel()
    ctrl = UnitController(rated_mw=PlantModel.RATED_MW)
    t = 0.0
    next_print = 0.0
    history = []

    def at(time):  # trigger helper
        return abs(t - time) < dt / 2

    print("=== Hydro unit simulation ===")
    while t < 1300:
        if at(1):
            ctrl.start()
        if at(300):
            ctrl.set_power(6.0)
        if at(450):
            ctrl.set_power(8.5)
        if at(600):
            plant.fault_temp_offset = 60.0      # inject bearing cooling failure
            ctrl._event(t, "** FAULT INJECTED: bearing cooling failure **")
        if at(800):
            plant.fault_temp_offset = 0.0     # cooling restored
        if at(820):
            ctrl.reset()                      # too early: bearing still hot, refused
        if at(1000):
            ctrl.reset()                      # bearing cooled down, accepted
        if at(1010):
            ctrl.start()
        if at(1200):
            ctrl.set_power(5.0)

        s = plant.sensors()
        cmd = ctrl.update(t, s, dt)
        plant.step(cmd, dt)

        if t >= next_print:
            history.append((t, ctrl.state.name, s.speed_pu, s.power_mw, s.gate_pos,
                            s.bearing_temp_c, s.reservoir_level_m))
            next_print += 50
        t += dt

    print("\n  time  state      speed   MW   gate  bearC   level")
    for h in history:
        print(f"{h[0]:6.0f}  {h[1]:<9} {h[2]:6.3f} {h[3]:5.2f} {h[4]:5.2f} {h[5]:6.1f} {h[6]:8.3f}")


if __name__ == "__main__":
    run_scenario()
