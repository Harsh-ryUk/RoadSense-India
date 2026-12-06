"""Dashboard edge estimate calibrated for the moving camera in the rainy Jodhpur clip."""
import cv2
import numpy as np


def dashboard_boundary(frame):
    """Return the first excluded row per column, or frame height for open road."""
    # Fixed working resolution makes gradient and smoothness costs independent of input size.
    width, height = 240, 135
    gray = cv2.cvtColor(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(gray, (5, 3), 0)
    padded = np.pad(blurred, ((4, 4), (0, 0)), mode='edge')
    above, below = padded[1:1 + height], padded[7:7 + height]
    dark_lip = ((above - below) / 32).clip(0, 1.6) * ((115 - below) / 60).clip(0, 1)
    first_row = 99
    costs = .34 - cv2.blur(dark_lip, (9, 3))[first_row:]
    # A zero-cost offscreen path allows the dashboard to disappear entirely.
    costs = np.vstack((costs, np.zeros(width, np.float32)))
    rows = np.arange(len(costs))
    previous = costs[:, 0]
    parents = np.empty(costs.shape, dtype=np.int32)
    for x in range(1, width):
        options = np.stack((np.r_[np.inf, previous[:-1]] + .65, previous,
                            np.r_[previous[1:], np.inf] + .65))
        step = options.argmin(axis=0)
        parents[:, x] = rows + step - 1
        previous = costs[:, x] + options[step, rows]

    y = previous.argmin()
    edge = np.empty(width)
    for x in range(width - 1, -1, -1):
        edge[x] = first_row + y
        if x:
            y = parents[y, x]
    # Bridge weak stretches of the shallow, asymmetric rim on this camera.
    for x in range(1, width):
        edge[x] = min(edge[x], edge[x - 1] + .13)
    for x in range(width - 2, -1, -1):
        edge[x] = min(edge[x], edge[x + 1] + .38)
    h, w = frame.shape[:2]
    curve = np.interp((np.arange(w) + .5) * width / w - .5, np.arange(width), edge)
    return np.where(curve >= height - .1, h, (curve - 2) * h / height).astype(int)
