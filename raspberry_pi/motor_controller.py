"""Stepper motor controller (28BYJ-48 + ULN2003) with safe simulation mode."""

import time
from typing import Callable, Dict, Optional, Tuple

HALF_STEP_SEQUENCE = (
    (1, 0, 0, 0),
    (1, 1, 0, 0),
    (0, 1, 0, 0),
    (0, 1, 1, 0),
    (0, 0, 1, 0),
    (0, 0, 1, 1),
    (0, 0, 0, 1),
    (1, 0, 0, 1),
)


class MotorController:
    """Controls sorting mechanism or simulates timing safely when hardware is disabled."""

    def __init__(
        self,
        enabled: bool = False,
        gpio_pins: Tuple[int, int, int, int] = (17, 18, 27, 22),
        bin_steps: Optional[Dict[str, int]] = None,
        step_delay: float = 0.002,
        hold_at_bin_sec: float = 1.2,
    ) -> None:
        self.enabled = enabled
        self.gpio_pins = gpio_pins
        self.bin_steps = bin_steps or {}
        self.step_delay = step_delay
        self.hold_at_bin_sec = hold_at_bin_sec
        self.current_step = 0
        self._devices = []

        if self.enabled:
            self._init_gpio()

    def _init_gpio(self) -> None:
        from gpiozero import OutputDevice

        self._devices = [OutputDevice(pin, active_high=True, initial_value=False) for pin in self.gpio_pins]

    def _release_coils(self) -> None:
        for dev in self._devices:
            dev.off()

    def _step_delta(self, delta_steps: int) -> None:
        if delta_steps == 0:
            return

        if not self.enabled:
            # Smooth simulation proportional to distance, capped for UI responsiveness.
            time.sleep(min(1.1, max(0.35, abs(delta_steps) * 0.00035)))
            self.current_step += delta_steps
            return

        direction = 1 if delta_steps > 0 else -1
        seq_len = len(HALF_STEP_SEQUENCE)
        for _ in range(abs(delta_steps)):
            self.current_step += direction
            pattern = HALF_STEP_SEQUENCE[self.current_step % seq_len]
            for dev, val in zip(self._devices, pattern):
                dev.value = val
            time.sleep(self.step_delay)

        self._release_coils()

    def sort_to_bin(
        self,
        label: str,
        on_state: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Move to target bin, pause to drop item, and return to home position (0)."""
        target = self.bin_steps.get(label, 0)

        if on_state:
            on_state("Sorting")
        self._step_delta(target - self.current_step)
        time.sleep(self.hold_at_bin_sec)

        if on_state:
            on_state("Returning")
        self._step_delta(-self.current_step)

        if on_state:
            on_state("Done")

    def home(self, on_state: Optional[Callable[[str], None]] = None) -> None:
        """Return mechanism to home position (0)."""
        if on_state:
            on_state("Returning")
        self._step_delta(-self.current_step)
        if on_state:
            on_state("Ready")

    def cleanup(self) -> None:
        self._release_coils()
        for dev in self._devices:
            dev.close()
        self._devices.clear()
