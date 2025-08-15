import math

import numpy as np
from direct.controls.InputState import InputState
import carb
import omni
from metadrive.utils import is_win, is_mac
import weakref
if (not is_win()) and (not is_mac()):
    try:
        import evdev
        from evdev import ecodes, InputDevice
    except ImportError:
        pass

from metadrive.utils import import_pygame

pygame, gfxdraw = import_pygame()


class Controller:
    def process_input(self, vehicle):
        raise NotImplementedError

    def process_others(self, *args, **kwargs):
        pass

class KeyboardController(Controller):
    STEERING_INCREMENT = 0.04
    STEERING_DECAY = 0.25
    STEERING_INCREMENT_WHEN_INVERSE_DIRECTION = 0.25

    THROTTLE_INCREMENT = 0.1
    THROTTLE_DECAY = 0.2

    BRAKE_INCREMENT = 0.5
    BRAKE_DECAY = 0.5

    def __init__(self):
        self.steering = 0.
        self.throttle_brake = 0.
        self.takeover = False
        self.np_random = np.random.RandomState(None)

        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._key_state = {
            "w": False,
            "a": False,
            "s": False,
            "d": False,
            "space": False,
        }
        self._key_map = {
            carb.input.KeyboardInput.W: "w",
            carb.input.KeyboardInput.A: "a",
            carb.input.KeyboardInput.S: "s",
            carb.input.KeyboardInput.D: "d",
            carb.input.KeyboardInput.SPACE: "space",
        }
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )

    def __del__(self):
        if hasattr(self, "_input") and hasattr(self, "_keyboard_sub"):
            self._input.unsubscribe_from_keyboard_events(self._appwindow, self._keyboard_sub)
            self._keyboard_sub = None

    def _on_keyboard_event(self, event: carb.input.KeyboardEvent, *args, **kwargs):
        key = self._key_map.get(event.input, None)
        if key is not None:
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                self._key_state[key] = True
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                self._key_state[key] = False
        return True

    def process_input(self, vehicle):
        left_key_pressed = self._key_state["a"]
        right_key_pressed = self._key_state["d"]
        up_key_pressed = self._key_state["w"]
        down_key_pressed = self._key_state["s"]
        self.takeover = self._key_state["space"]

        # Steering logic
        if not (left_key_pressed or right_key_pressed):
            if self.steering > 0.:
                self.steering -= self.STEERING_DECAY
                self.steering = max(0., self.steering)
            elif self.steering < 0.:
                self.steering += self.STEERING_DECAY
                self.steering = min(0., self.steering)
        elif left_key_pressed:
            if self.steering >= 0.0:
                self.steering += self.STEERING_INCREMENT
            else:
                self.steering += self.STEERING_INCREMENT_WHEN_INVERSE_DIRECTION
        elif right_key_pressed:
            if self.steering <= 0.:
                self.steering -= self.STEERING_INCREMENT
            else:
                self.steering -= self.STEERING_INCREMENT_WHEN_INVERSE_DIRECTION

        # Throttle/brake logic
        if not (up_key_pressed or down_key_pressed):
            if self.throttle_brake > 0.:
                self.throttle_brake -= self.THROTTLE_DECAY
                self.throttle_brake = max(self.throttle_brake, 0.)
            elif self.throttle_brake < 0.:
                self.throttle_brake += self.BRAKE_DECAY
                self.throttle_brake = min(0., self.throttle_brake)
        elif up_key_pressed:
            self.throttle_brake = max(self.throttle_brake, 0.)
            self.throttle_brake += self.THROTTLE_INCREMENT
        elif down_key_pressed:
            self.throttle_brake = min(self.throttle_brake, 0.)
            self.throttle_brake -= self.BRAKE_INCREMENT

        rand = self.np_random.rand() / 10000
        self.steering += rand

        self.throttle_brake = min(max(-1., self.throttle_brake), 1.)
        self.steering = min(max(-1., self.steering), 1.)

        return np.array([[self.throttle_brake, self.steering]], dtype=np.float64)


class SteeringWheelController(Controller):
    RIGHT_SHIFT_PADDLE = 4
    LEFT_SHIFT_PADDLE = 5
    STEERING_MAKEUP = 1.5

    def __init__(self):
        try:
            import evdev
            from evdev import ecodes, InputDevice
        except ImportError:
            print(
                "Fail to load evdev, which is required for steering wheel control. "
                "Install evdev via pip install evdev"
            )
        pygame.display.init()
        pygame.joystick.init()
        assert not is_win(), "Steering Wheel is supported in linux and mac only"
        assert pygame.joystick.get_count() > 0, "Please connect Steering Wheel or use keyboard input"
        print("Successfully Connect your Steering Wheel!")

        ffb_device = evdev.list_devices()[0]
        self.ffb_dev = InputDevice(ffb_device)

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()

        self.right_shift_paddle = False
        self.left_shift_paddle = False

        self.button_circle = False
        self.button_rectangle = False
        self.button_triangle = False
        self.button_x = False

        self.button_up = False
        self.button_down = False
        self.button_right = False
        self.button_left = False

    def process_input(self, vehicle):
        pygame.event.pump()
        steering = -self.joystick.get_axis(0)
        throttle_brake = -self.joystick.get_axis(2) + self.joystick.get_axis(3)
        offset = 30
        val = int(65535 * (vehicle.speed_km_h + offset) / (120 + offset)) if vehicle is not None else 0
        self.ffb_dev.write(ecodes.EV_FF, ecodes.FF_AUTOCENTER, val)
        self.right_shift_paddle = True if self.joystick.get_button(self.RIGHT_SHIFT_PADDLE) else False
        self.left_shift_paddle = True if self.joystick.get_button(self.LEFT_SHIFT_PADDLE) else False

        self.left_shift_paddle = True if self.joystick.get_button(self.LEFT_SHIFT_PADDLE) else False
        self.left_shift_paddle = True if self.joystick.get_button(self.LEFT_SHIFT_PADDLE) else False

        self.button_circle = True if self.joystick.get_button(2) else False
        self.button_rectangle = True if self.joystick.get_button(1) else False
        self.button_triangle = True if self.joystick.get_button(3) else False
        self.button_x = True if self.joystick.get_button(0) else False

        hat = self.joystick.get_hat(0)
        self.button_up = True if hat[-1] == 1 else False
        self.button_down = True if hat[-1] == -1 else False
        self.button_left = True if hat[0] == -1 else False
        self.button_right = True if hat[0] == 1 else False

        return [steering * self.STEERING_MAKEUP, throttle_brake / 2]


# class XboxController(Controller):
#     """Control class for Xbox wireless controller
#     Accept both wired and wireless connection
#     Max steering, throttle, and break are bound by _discount.

#     See https://www.pygame.org/docs/ref/joystick.html#xbox-360-controller-pygame-2-x for key mapping.
#     """
#     STEERING_DISCOUNT = 0.5
#     THROTTLE_DISCOUNT = 0.4
#     BREAK_DISCOUNT = 0.5

#     BUTTON_A_MAP = 0
#     BUTTON_B_MAP = 1
#     BUTTON_X_MAP = 2
#     BUTTON_Y_MAP = 3

#     STEERING_AXIS = 0  # Left stick left-right direction.
#     THROTTLE_AXIS = 4  # Right stick up-down direction.
#     TAKEOVER_AXIS_2 = 2  # Right trigger
#     TAKEOVER_AXIS_1 = 5  # Left trigger

#     def __init__(self):
#         try:
#             import evdev
#             from evdev import ecodes, InputDevice
#         except ImportError:
#             print(
#                 "Fail to load evdev, which is required for steering wheel control. "
#                 "Install evdev via pip install evdev"
#             )
#         pygame.display.init()
#         pygame.joystick.init()
#         assert not is_win(), "Joystick is supported in linux and mac only"
#         assert pygame.joystick.get_count() > 0, "Please connect joystick or use keyboard input"
#         print("Successfully Connect your Joystick!")

#         self.joystick = pygame.joystick.Joystick(0)
#         self.joystick.init()
        
#         # print(self.joystick.get_axis(0))
#         # print(self.joystick.get_axis(1))
#         # print(self.joystick.get_axis(2))
#         # print(self.joystick.get_axis(3))
#         # print(self.joystick.get_axis(4))
#         # print(self.joystick.get_axis(5))

#         self.button_x = False
#         self.button_y = False
#         self.button_a = False
#         self.button_b = False

#         self.button_up = False
#         self.button_down = False
#         self.button_right = False
#         self.button_left = False

#     def process_input(self, vehicle):
#         pygame.event.pump()
#         steering = -self.joystick.get_axis(self.STEERING_AXIS)
#         if abs(steering) < 0.05:
#             steering = 0
#         elif steering < 0:
#             steering = -(math.pow(2, abs(steering) * self.STEERING_DISCOUNT) - 1)
#         else:
#             steering = math.pow(2, abs(steering) * self.STEERING_DISCOUNT) - 1

#         raw_throttle_brake = -self.joystick.get_axis(self.THROTTLE_AXIS)
#         if abs(raw_throttle_brake) < 0.05:
#             throttle_brake = 0
#         elif raw_throttle_brake < 0:
#             throttle_brake = -(math.pow(2, abs(raw_throttle_brake) * self.BREAK_DISCOUNT) - 1)
#         else:
#             throttle_brake = math.pow(2, abs(raw_throttle_brake) * self.THROTTLE_DISCOUNT) - 1

#         # print(self.joystick.get_axis(0))
#         # print(self.joystick.get_axis(1))
#         # print(self.joystick.get_axis(2))
#         # print(self.joystick.get_axis(3))
#         # print(self.joystick.get_axis(4))
#         # print(self.joystick.get_axis(5))
#         self.takeover = (
#             self.joystick.get_axis(self.TAKEOVER_AXIS_2) > -0.9 or self.joystick.get_axis(self.TAKEOVER_AXIS_1) > -0.9
#         )

#         self.button_x = True if self.joystick.get_button(self.BUTTON_X_MAP) else False
#         self.button_y = True if self.joystick.get_button(self.BUTTON_Y_MAP) else False
#         self.button_a = True if self.joystick.get_button(self.BUTTON_A_MAP) else False
#         self.button_b = True if self.joystick.get_button(self.BUTTON_B_MAP) else False

#         hat = self.joystick.get_hat(0)
#         self.button_up = True if hat[-1] == 1 else False
#         self.button_down = True if hat[-1] == -1 else False
#         self.button_left = True if hat[0] == -1 else False
#         self.button_right = True if hat[0] == 1 else False

#         return [steering, throttle_brake]


# class XboxController(Controller):
#     """
#     Isaac Sim/Omniverse Xbox controller.
#     Returns [steering, throttle_brake] in [-1, 1].
#     Sets self.takeover = True if LT or RT is pressed.
#     """
#     DEADZONE = 0.025

#     def __init__(self, steering_sensitivity=1.0, throttle_sensitivity=1.0):
#         self.steering_sensitivity = steering_sensitivity
#         self.throttle_sensitivity = throttle_sensitivity

#         self._appwindow = omni.appwindow.get_default_app_window()
#         print(self._appwindow.get_gamepad(0))
#         print(self._appwindow.get_gamepad(1))
#         print(self._appwindow.get_gamepad(2))
#         self._input = carb.input.acquire_input_interface()
#         self._gamepad = self._appwindow.get_gamepad(0)
#         self._base_command_raw = np.zeros([2, 2])  # [direction, axis]: 0=pos, 1=neg; 0=steer, 1=throttle

#         self.takeover = False
#         self._lt_value = 0.0
#         self._rt_value = 0.0

#         self._create_key_bindings()
#         self._gamepad_sub = self._input.subscribe_to_gamepad_events(
#             self._gamepad,
#             lambda event, *args, obj=self: obj._on_gamepad_event(event, *args),
#         )

#     def __del__(self):
#         if hasattr(self, "_input") and hasattr(self, "_gamepad_sub"):
#             self._input.unsubscribe_from_gamepad_events(self._gamepad, self._gamepad_sub)
#             self._gamepad_sub = None

#     def _create_key_bindings(self):
#         self._INPUT_STICK_VALUE_MAPPING = {
#             carb.input.GamepadInput.LEFT_STICK_RIGHT: (0, 0, self.steering_sensitivity),  # steer +
#             carb.input.GamepadInput.LEFT_STICK_LEFT: (1, 0, self.steering_sensitivity),   # steer -
#             carb.input.GamepadInput.RIGHT_TRIGGER: (0, 1, self.throttle_sensitivity),     # throttle +
#             carb.input.GamepadInput.LEFT_TRIGGER: (1, 1, self.throttle_sensitivity),      # throttle -
#         }
#         self._LT_INPUT = carb.input.GamepadInput.LEFT_TRIGGER
#         self._RT_INPUT = carb.input.GamepadInput.RIGHT_TRIGGER

#     def _on_gamepad_event(self, event: carb.input.GamepadEvent, *args, **kwargs):
#         cur_val = event.value
#         if abs(cur_val) < self.DEADZONE:
#             cur_val = 0.0
#         if event.input in self._INPUT_STICK_VALUE_MAPPING:
#             direction, axis, scale = self._INPUT_STICK_VALUE_MAPPING[event.input]
#             self._base_command_raw[direction, axis] = scale * cur_val
#         if event.input == self._LT_INPUT:
#             self._lt_value = cur_val
#         if event.input == self._RT_INPUT:
#             self._rt_value = cur_val
#         # Takeover if either trigger is pressed past deadzone
#         self.takeover = (self._lt_value > self.DEADZONE) or (self._rt_value > self.DEADZONE)
#         return True

#     def _resolve_command_buffer(self, raw_command: np.ndarray) -> np.ndarray:
#         # For each axis, pick the max of positive/negative, and set sign
#         command_sign = raw_command[1, :] > raw_command[0, :]
#         command = raw_command.max(axis=0)
#         command[command_sign] *= -1
#         # Clamp to [-1, 1]
#         command = np.clip(command, -1.0, 1.0)
#         return command

#     def process_input(self, vehicle):
#         # Returns [steering, throttle_brake] in [-1, 1]
#         command = self._resolve_command_buffer(self._base_command_raw)
#         steering = command[0]
#         throttle_brake = command[1]
#         return [throttle_brake, steering]