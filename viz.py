"""Live rerun view for the place env / demo collector.

LeRobot's log_rerun_data logs camera images as `static` (no timeline): each frame overwrites the last one and the
viewer often keeps showing the first frame. Here every frame is logged on a "step" timeline (JPEG), so the viewer
follows live, and a fixed layout (cameras on top, curves below) is sent once.
Best effort: any rerun error turns the display off and never stops the arm.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("viz")


class Viz:
    def __init__(self, name: str, cameras=("ego", "external_D455"), plots=()):
        import rerun as rr
        import rerun.blueprint as rrb

        self.rr = rr
        self.t = 0
        self.ok = True
        rr.init(name)
        rr.spawn(memory_limit="10%")  # start BEFORE the cameras open (see CLAUDE.md)
        cams = [rrb.Spatial2DView(origin=f"camera/{c}", name=c) for c in cameras]
        curves = [rrb.TimeSeriesView(origin=f"plot/{p}", name=p) for p in plots]
        rows = [rrb.Horizontal(*cams)]
        if curves:
            rows.append(rrb.Horizontal(*curves))
        rr.send_blueprint(rrb.Blueprint(rrb.Vertical(*rows), collapse_panels=True))

    def log(self, images: dict | None = None, **scalars):
        if not self.ok:
            return
        try:
            import cv2

            rr = self.rr
            self.t += 1
            rr.set_time("step", sequence=self.t)
            for k, img in (images or {}).items():
                small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
                rr.log(f"camera/{k}", rr.Image(small).compress(jpeg_quality=80))
            for k, v in scalars.items():
                if v is None:
                    continue
                rr.log(f"plot/{k}", rr.Scalars(np.atleast_1d(np.asarray(v, dtype=np.float64))))
        except Exception as e:  # noqa: BLE001
            log.warning("rerun display error (display turned off): %s", e)
            self.ok = False
