"""Profile-scoped presentation timing, including immediate reduced-motion completion."""
from dataclasses import dataclass

from PySide6.QtCore import (QAbstractAnimation, QAnimationGroup, QEvent, QObject,
                           QParallelAnimationGroup, QPropertyAnimation, QVariantAnimation, Signal)
from shiboken6 import isValid

from app.settings.motion import MotionSettings


@dataclass(frozen=True)
class MotionPolicy:
    reduced_motion: bool = False
    speed: float = 1.0

    def duration(self, milliseconds):
        return 0 if self.reduced_motion else max(1, round(milliseconds / self.speed))


_DEFAULT = MotionPolicy()


def motion_policy(owner):
    fallback = None
    while owner is not None:
        controller = getattr(owner, "motion_controller", None)
        if controller is not None:
            return controller
        policy = getattr(owner, "_motion_policy", None)
        if policy is not None and fallback is None:
            fallback = policy
        owner = owner.parent()
    return fallback or _DEFAULT


class MotionController(QObject):
    changed = Signal()

    def __init__(self, window, preferences=None):
        super().__init__(window)
        self.window = window
        self.settings = MotionSettings.for_preferences(preferences)
        self.reduced_motion = self.settings.reduced_motion
        self.speed = self.settings.speed
        self.notice = ("The saved motion settings are unreadable. Your settings were preserved."
                       if self.settings.load_error else "")

    def duration(self, milliseconds):
        return self.snapshot().duration(milliseconds)

    def snapshot(self):
        return MotionPolicy(self.reduced_motion, self.speed)

    def select(self, *, reduced_motion=None, speed=None):
        try:
            self.settings.select(reduced_motion=reduced_motion, speed=speed)
        except (OSError, ValueError, TypeError):
            self.notice = "Could not save the motion settings. Your settings were preserved."
            self.changed.emit()
            raise
        self.notice = ""
        self.use_policy(MotionPolicy(self.settings.reduced_motion, self.settings.speed))

    def use_policy(self, policy):
        self.reduced_motion, self.speed = policy.reduced_motion, policy.speed
        animations = self.window.findChildren(QAbstractAnimation)
        roots = {}
        for animation in animations:
            if not isinstance(animation, _MotionAnimation):
                continue
            root = animation
            while isinstance(root.parent(), QAnimationGroup):
                root = root.parent()
            if root.state() != QAbstractAnimation.State.Stopped:
                duration = root.duration()
                roots[root] = root.currentTime() / max(1, duration)
        for animation in animations:
            if isinstance(animation, _MotionAnimation) and isValid(animation):
                animation._prepare_motion()
        for animation, progress in roots.items():
            if not isValid(animation):
                continue
            if self.reduced_motion:
                if animation.loopCount() < 0:
                    animation.stop()
                    animation.setCurrentTime(0)
                else:
                    animation.setCurrentTime(max(0, animation.totalDuration()))
                    if animation.state() != QAbstractAnimation.State.Stopped:
                        animation.stop()
            elif animation.state() != QAbstractAnimation.State.Stopped:
                animation.setCurrentTime(round(animation.duration() * progress))
        self.changed.emit()

    def release(self):
        self.settings.close()
        self.changed.emit()


class _MotionAnimation:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._motion_base_duration = self.duration()

    def setDuration(self, milliseconds):  # noqa: N802
        self._motion_base_duration = milliseconds
        self._prepare_motion(defer_completion=True)

    def _prepare_motion(self, *, defer_completion=False):
        policy = motion_policy(self)
        # Infinite artwork freezes at its first frame instead of looping at 0ms.
        duration = (self._motion_base_duration if self.loopCount() < 0 and policy.reduced_motion
                    else policy.duration(self._motion_base_duration))
        # Constructors connect valueChanged after assigning start/end values.
        # Defer zero-duration evaluation until start(), when observers are ready.
        if duration == 0 and defer_completion:
            duration = max(1, self._motion_base_duration)
        super().setDuration(duration)

    def start(self, *args, **kwargs):
        self._prepare_motion()
        if self.loopCount() < 0 and motion_policy(self).reduced_motion:
            self.stop()
            self.setCurrentTime(0)
            return
        return super().start(*args, **kwargs)

    def resume(self):
        # Hidden image frames can move between parents while a reveal is paused.
        self._prepare_motion()
        if motion_policy(self).reduced_motion:
            self.setCurrentTime(max(0, self.totalDuration()))
            self.stop()
            return
        return super().resume()


class MotionVariantAnimation(_MotionAnimation, QVariantAnimation):
    pass


class MotionPropertyAnimation(_MotionAnimation, QPropertyAnimation):
    pass


class MotionParallelAnimationGroup(QParallelAnimationGroup):
    def start(self, *args, **kwargs):
        for animation in self.findChildren(QAbstractAnimation):
            if isinstance(animation, _MotionAnimation):
                animation._prepare_motion()
        return super().start(*args, **kwargs)


class _MotionWatch(QObject):
    def __init__(self, owner, callback):
        super().__init__(owner)
        self.owner, self.callback, self.controller = owner, callback, None
        owner.installEventFilter(self)
        self._connect()

    def _connect(self):
        policy = motion_policy(self.owner)
        controller = policy if isinstance(policy, MotionController) else None
        if controller is not self.controller:
            if self.controller is not None and isValid(self.controller):
                if controller is None:
                    # Preserve presentation timing during a temporary handoff.
                    self.owner._motion_policy = self.controller.snapshot()
                self.controller.changed.disconnect(self.callback)
            self.controller = controller
            if controller is not None:
                controller.changed.connect(self.callback)
        self.callback()

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() in (QEvent.Type.ParentChange, QEvent.Type.Show):
            self._connect()
        return False


def watch_motion(owner, callback):
    return _MotionWatch(owner, callback)
