"""GazeController with a colour locator: the target is found where it is, not only where it is recalled to be."""

import numpy as np

from foveavla_client import gaze

WIDTH, HEIGHT = 640, 360
BLUE_RGB = (20, 40, 200)


def _view(*squares):
    """A grey view with blue squares (centre x, centre y, side in pixels)."""
    image = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
    for x, y, side in squares:
        image[y - side // 2 : y + side // 2, x - side // 2 : x + side // 2] = BLUE_RGB
    return image


def _box(x, y, half=48):
    return np.array([(x - half) / WIDTH, (y - half) / HEIGHT, (x + half) / WIDTH, (y + half) / HEIGHT], np.float32)


def test_target_near_the_recall_box_is_measured():
    controller = gaze.GazeController({2: gaze.BLUE})
    controller.update(_view((300, 200, 30)), 2, _box(320, 190))
    np.testing.assert_allclose(controller.measured * [WIDTH, HEIGHT], [299.5, 199.5], atol=1.0)


def test_target_away_from_the_recall_box_is_found_in_the_whole_view():
    image = _view((520, 280, 30))
    controller = gaze.GazeController({2: gaze.BLUE})
    box = controller.update(image, 2, _box(150, 100))
    np.testing.assert_allclose(controller.measured * [WIDTH, HEIGHT], [519.5, 279.5], atol=1.0)
    np.testing.assert_allclose((box[:2] + box[2:]) / 2 * [WIDTH, HEIGHT], [519.5, 279.5], atol=1.0)
    recalled = gaze.GazeController({2: gaze.BLUE}, search=False)
    recalled.update(image, 2, _box(150, 100))
    assert recalled.measured is None


def test_a_small_patch_of_the_colour_away_from_the_recall_box_is_not_the_target():
    controller = gaze.GazeController({2: gaze.BLUE})
    controller.update(_view((520, 280, 12)), 2, _box(150, 100))  # 144 pixels: enough nearby, not in the whole view
    assert controller.measured is None
    controller.update(_view((160, 110, 12)), 2, _box(150, 100))
    assert controller.measured is not None


def test_the_largest_blob_wins_and_a_wide_one_is_not_a_cube():
    assert gaze.BLUE(_view((100, 100, 20), (500, 250, 34)), np.zeros(2), np.inf)[0] > 400
    assert gaze.BLUE(_view((300, 200, 120)), np.zeros(2), np.inf) is None


def test_glide_moves_the_box_to_a_measured_target_over_some_queries_but_not_the_measurement():
    first, second = _view((150, 100, 30)), _view((150, 100, 30), (520, 280, 34))
    controller = gaze.GazeController({1: gaze.BLUE, 2: gaze.BLUE}, glide=3.75)
    controller.update(first, 1, _box(150, 100))  # the first fixation of an episode has nowhere to come from
    np.testing.assert_allclose((controller.box[:2] + controller.box[2:]) / 2 * [WIDTH, HEIGHT], [149.5, 99.5], atol=1.0)
    centres = []
    for _ in range(5):
        box = controller.update(second, 2, _box(500, 270))
        np.testing.assert_allclose(controller.measured * [WIDTH, HEIGHT], [519.5, 279.5], atol=1.0)
        centres.append((box[0] + box[2]) / 2 * WIDTH)
    assert 150 < centres[0] < 180 and centres[0] < centres[1] < centres[2] < centres[3] < 519.5
    np.testing.assert_allclose(centres[3:], [514.6, 519.5], atol=1.0)
