import numpy as np, cv2
from core import *
txt = ('[{"bbox_2d": [100, 100, 300, 300], "label": "hardhat"}, {"bbox_2d": [101, 101, 301, 299], "label": "hardhat"},'
       '{"bbox_2d": [500, 400, 900, 990], "label": "vest"}, {"bbox_2d": [10, 10, 50')   # truncated
d = parse_vlm(txt, 2000, 1000)
assert len(d) == 2, d                      # dup removed, truncated tail dropped
assert d[0]["box"] == [200, 100, 600, 300], d[0]
img = np.full((1000, 2000, 3), 120, np.uint8)
out = draw_detections(img, d); assert out.shape == img.shape and (out != img).any()
assert count_labels(d) == {"hardhat": 1, "vest": 1}
assert compliance_status(d)[0] == "ok"
assert compliance_status([])[0] == "inconclusive"
assert compliance_status([{"label": "no_hardhat", "conf": .9, "box": [0,0,1,1]}])[0] == "violation"
assert parse_vlm("[]", 10, 10) == []
assert len(frames_to_zip([img], ["a.jpg"])) > 100
print("core tests passed; ffmpeg:", ffmpeg_available())
