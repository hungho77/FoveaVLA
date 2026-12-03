"""Gaze in four steps: know what to look at, recall where it was, correct against what is seen, hold.

A model that predicts only the future box in full-view coordinates recalls: on episodes it has not seen, nearly all of
its boxes are boxes of some training episode, a few tens of pixels off. A gaze model (three groups of four location
tokens instead of one) says more, and the client turns that into a steady gaze:

  focus       what the current subtask looks at, an index into the config's focus names ("what");
  recall box  the future box in full-view coordinates, as before ("where it was", coarse);
  foveal box  the same box in the frame of the foveal image the model was shown ("where it is": the target is several
              times larger there than in the full view, and training crops are jittered, so this has to be measured
              rather than recalled). Meaningful only while the target is inside that image.

`GazeController` runs on the client, where the native-resolution frame is. Per query it takes the model's three
outputs and returns the box to crop the next foveal image with:
  * a new fixation starts when the focus changes or the recall box moves away for two queries in a row; the gaze jumps
    to the recall box (a saccade);
  * within a fixation the gaze is corrected by measurements of where the target is: from a locator registered for the
    focus (e.g. `ColorLocator`), else from the foveal box. Measurements farther from the recall box than half a
    foveal image (`gate`) are not trusted;
  * a locator that finds nothing near the recall box is asked to look in the whole view: the recall box is where the
    target was in training episodes, and a target that is somewhere else is still the thing to look at;
  * the gaze is the median of the measurements, and once a few agree it is locked: later measurements that disagree
    (the object is being carried away, or is hidden by the hand) are ignored until the next fixation;
  * with `glide`, the box moves to a measured target over that many queries instead of at once: for a model whose
    training windows did so (build_focus_boxes.py --saccade 30: 3.75 queries of 8 frames). Such a model reads from
    a foveal image of the target that the hand is there. The measurement itself (`measured`) is not delayed.

All boxes are xyxy, normalized to the view they refer to.
"""

from collections.abc import Callable, Mapping
import dataclasses

import cv2
import numpy as np

FOCUS_SLOTS = 16  # focus k is encoded as the box [k/16, 1/4, (k+1)/16, 3/4]: its x tokens carry the index
# The foveal box is stored with this margin around the foveal image, so a box that sticks out of it still encodes:
# foveal coordinate u in [-MARGIN, 1 + MARGIN] <-> stored (u + MARGIN) / (1 + 2 * MARGIN) in [0, 1].
FOVEAL_MARGIN = 0.5

# (image, centre, radius) -> where the target is (pixels), or None. An infinite radius asks for the whole view.
Locator = Callable[[np.ndarray, np.ndarray, float], np.ndarray | None]


def focus_to_box(index: int) -> np.ndarray:
    if not 0 <= index < FOCUS_SLOTS:
        raise ValueError(f"focus index must be in [0, {FOCUS_SLOTS}), got {index}")
    return np.array([index / FOCUS_SLOTS, 0.25, (index + 1) / FOCUS_SLOTS, 0.75], np.float32)


def box_to_focus(box: np.ndarray) -> int:
    box = np.asarray(box, np.float64)
    return int(np.clip(np.floor((box[0] + box[2]) / 2 * FOCUS_SLOTS), 0, FOCUS_SLOTS - 1))


def to_foveal_frame(box: np.ndarray, region: np.ndarray) -> np.ndarray | None:
    """`box` (normalized to the full view) as stored for the foveal image that shows `region` of the full view;
    None when the centre of the box is outside that image."""
    box, region = np.asarray(box, np.float64), np.asarray(region, np.float64)
    if not (np.all(np.isfinite(box)) and np.all(np.isfinite(region))) or np.any(region[2:] <= region[:2]):
        return None
    local = (box - np.tile(region[:2], 2)) / np.tile(region[2:] - region[:2], 2)
    centre = (local[:2] + local[2:]) / 2
    if np.any(centre <= 0) or np.any(centre >= 1):
        return None
    stored = np.clip((local + FOVEAL_MARGIN) / (1 + 2 * FOVEAL_MARGIN), 0.0, 1.0)
    if np.any(stored[2:] <= stored[:2]):
        return None
    return stored.astype(np.float32)


def from_foveal_frame(stored: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Inverse of `to_foveal_frame`: the box in full-view coordinates (not clipped to the view)."""
    stored, region = np.asarray(stored, np.float64), np.asarray(region, np.float64)
    local = stored * (1 + 2 * FOVEAL_MARGIN) - FOVEAL_MARGIN
    return (local * np.tile(region[2:] - region[:2], 2) + np.tile(region[:2], 2)).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class ColorLocator:
    """Centre of the largest dense cluster of one colour near a point: for objects whose colour nothing else in the
    scene has. `rule` maps the int R, G, B planes to a mask; `min_pixels` and `half` (pixels) are for a 640 px wide
    image and scale with the image width.

    A cluster counts only if it is a blob: at least `min_pixels`, filling at least `min_fill` of its bounding box.
    Thin or scattered pixels of the colour (a servo wire, the edge of the arm) are not the object, and a wrong
    measurement is worse than none: the gaze, and with a reach model the hand, go where it says.

    With an infinite radius the whole view is searched: the largest connected blob no wider than `2 * half`, of at
    least `search_pixels` (the object in full view: away from where it is expected, a part of it is not enough)."""

    rule: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    min_pixels: int = 100
    min_fill: float = 0.2
    half: int = 25
    search_pixels: int = 300

    def __call__(self, image: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray | None:
        height, width = image.shape[:2]
        scale = width / 640.0
        if not np.isfinite(radius):
            return self._largest_blob(image, scale)
        x0, y0 = (max(int(c - radius), 0) for c in centre)
        x1, y1 = min(int(centre[0] + radius) + 1, width), min(int(centre[1] + radius) + 1, height)
        if x1 <= x0 or y1 <= y0:
            return None
        r, g, b = (image[y0:y1, x0:x1, c].astype(int) for c in range(3))
        ys, xs = np.nonzero(self.rule(r, g, b))
        minimum = self.min_pixels * scale**2
        if len(xs) < minimum:
            return None
        keep = (np.abs(xs - np.median(xs)) < self.half * scale) & (np.abs(ys - np.median(ys)) < self.half * scale)
        if keep.sum() < minimum:
            return None
        xs, ys = xs[keep], ys[keep]
        if len(xs) < self.min_fill * (np.ptp(xs) + 1) * (np.ptp(ys) + 1):
            return None
        return np.array([x0 + xs.mean(), y0 + ys.mean()])

    def _largest_blob(self, image: np.ndarray, scale: float) -> np.ndarray | None:
        r, g, b = (image[..., c].astype(int) for c in range(3))
        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            self.rule(r, g, b).astype(np.uint8), connectivity=8
        )
        best = None
        for index in range(1, count):
            area, wide, high = (stats[index, k] for k in (cv2.CC_STAT_AREA, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            if (
                area < max(self.search_pixels * scale**2, self.min_fill * wide * high)
                or max(wide, high) > 2 * self.half * scale
            ):
                continue
            if best is None or area > stats[best, cv2.CC_STAT_AREA]:
                best = index
        return None if best is None else np.asarray(centroids[best], np.float64)


# The cubes of hungho77/so101-left-arm-task3 (thresholds of examples/so101/color_track.py; the arm is cyan, so blue
# asks for little green).
RED = ColorLocator(lambda r, g, b: (r > 110) & (r > 2.0 * g) & (r > 1.6 * b))
BLUE = ColorLocator(lambda r, g, b: (b > 90) & (b > 1.5 * g) & (b > 2.5 * r))


class GazeController:
    """Turns the outputs of a gaze model into the box to crop the next foveal image with. Distances are pixels of a
    640 px wide view and scale with the width of the images passed in."""

    def __init__(
        self,
        locators: Mapping[int, Locator] | None = None,
        *,
        saccade: float = 60.0,
        gate: float = 90.0,
        lock_count: int = 3,
        lock_radius: float = 6.0,
        release: float = 15.0,
        use_foveal_box: bool = True,
        search: bool = True,
        glide: float = 0.0,
    ):
        self._locators = dict(locators or {})
        self._saccade, self._gate = saccade, gate
        self._lock_count, self._lock_radius, self._release = lock_count, lock_radius, release
        self._use_foveal_box = use_foveal_box
        self._search = search  # a locator that finds nothing near the recall box looks in the whole view
        self._glide = glide  # queries over which the box moves from the last fixation to a measured target
        self.reset()

    def reset(self) -> None:
        self.focus: int | None = None
        self.locked = False
        self.source = "none"  # where the current gaze comes from: none | recall | locator | foveal
        self._recalls: list[np.ndarray] = []
        self._measurements: list[np.ndarray] = []
        self._away = 0
        self._age = 0  # queries of this fixation
        self._origin: np.ndarray | None = None  # where the box was when this fixation started (xy normalized)
        self._gaze: np.ndarray | None = None  # centre, pixels
        self.box: np.ndarray | None = None  # the box last returned
        # Where the target was measured to be (xy normalized to the view): the median of the measurements of this
        # fixation, None while there is none. The anchor of a reach model's actions (`observation/gaze_point`).
        self.measured: np.ndarray | None = None

    def update(
        self,
        image: np.ndarray,
        focus: int,
        recall_box: np.ndarray,
        foveal_box: np.ndarray | None = None,
        region: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """`image`: the current native-resolution full view (HxWx3 uint8). `recall_box`: the model's future box in
        the full view. `foveal_box` with `region`: the model's foveal box (as returned, None when invalid) and the
        part of the full view shown by the foveal image of this query (None when that was the whole view).

        Returns the box to crop the next foveal image with; with an invalid recall box, the box returned last (None
        before the first valid one: show the whole view)."""
        height, width = image.shape[:2]
        size = np.array([width, height], np.float64)
        scale = width / 640.0
        recall_box = np.asarray(recall_box, np.float64)
        if recall_box.shape != (4,) or not np.all(np.isfinite(recall_box)) or np.any(recall_box[2:] <= recall_box[:2]):
            return self.box
        recall = (recall_box[:2] + recall_box[2:]) / 2 * size

        reference = np.median(self._recalls, 0) if self._recalls else None
        self._away = self._away + 1 if reference is not None and _far(recall, reference, self._saccade * scale) else 0
        if self._gaze is None or focus != self.focus or self._away >= 2:
            self.focus, self.locked, self.source = focus, False, "recall"
            self._recalls, self._measurements, self._away, self.measured = [], [], 0, None
            self._age, self._origin = 0, None if self.box is None else (self.box[:2] + self.box[2:]) / 2
        self._age += 1
        if self._away == 0:
            self._recalls.append(recall)
        reference = np.median(self._recalls, 0)

        measured, source, anywhere = None, "recall", False
        if focus in self._locators:
            start = self._gaze if self._measurements else reference
            measured, source = self._locators[focus](image, start, self._gate * scale), "locator"
            if measured is None and not self._measurements and self._search:
                measured, anywhere = self._locators[focus](image, start, np.inf), True
        elif self._use_foveal_box and foveal_box is not None and region is not None and np.all(np.isfinite(region)):
            box = from_foveal_frame(foveal_box, region)
            if np.all(np.isfinite(box)) and np.all(box[2:] > box[:2]):
                measured, source = (box[:2] + box[2:]) / 2 * size, "foveal"
        if measured is not None and not anywhere and _far(measured, reference, self._gate * scale):
            measured = None  # not near where the target is recalled to be: not the target
        if measured is not None and self.locked and _far(measured, self._gaze, self._release * scale):
            measured = None  # the gaze is locked and the thing seen is elsewhere: it moved or is hidden
        if measured is not None:
            self._measurements.append(np.asarray(measured, np.float64))
            self.source = source
        if self._measurements:
            self._gaze = np.median(self._measurements, 0)
            self.measured = (self._gaze / size).astype(np.float32)
            near = [m for m in self._measurements if not _far(m, self._gaze, self._lock_radius * scale)]
            self.locked = self.locked or len(near) >= self._lock_count
        else:
            self._gaze = reference

        half = np.minimum((recall_box[2:] - recall_box[:2]) / 2, 0.5)
        centre = self._gaze / size
        if self._measurements and self._origin is not None and self._age - 0.5 < self._glide:
            # The recall box of such a model moves by itself; a measured target is there at once.
            part = (self._age - 0.5) / self._glide
            centre = self._origin + part * part * (3 - 2 * part) * (centre - self._origin)
        centre = np.clip(centre, half, 1 - half)
        self.box = np.concatenate([centre - half, centre + half]).astype(np.float32)
        return self.box


def _far(a: np.ndarray, b: np.ndarray, limit: float) -> bool:
    return bool(np.hypot(*(np.asarray(a) - np.asarray(b))) > limit)
