"""Build the small picture compressor behind session 5 and write it to assets/dfm-squeeze.js.

    python3 materials/dfm_pca.py

2,000 pictures of 16 x 16 pixels (four outlines, random size and place) go through principal component
analysis, the simplest compressor that learns from examples. Shipped: the average picture and the 64
strongest patterns, rounded to 4 decimals.
"""
import json
import os

import numpy as np

from dfm_reference import POLY, raster

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)
X = np.array([raster(POLY[i % 4], *rng.uniform(-.35, .35, 2), rng.uniform(.7, 1.05)) for i in range(2000)])
mean = X.mean(0)
V = np.linalg.svd(X - mean, full_matrices=False)[2][:64]
q = lambda a: [int(round(v * 10000)) for v in a]
data = {"scale": 10000, "mean": q(mean), "parts": [q(v) for v in V]}
js = ("/* Average picture and 64 patterns, from dfm_pca.py. Generated: do not edit. */\n(function (r) { var W = "
      + json.dumps(data, separators=(",", ":")) + ";\n"
      "if (typeof module !== \"undefined\" && module.exports) module.exports = W; else r.DFM_SQUEEZE = W; })(typeof window !== \"undefined\" ? window : this);\n")
open(os.path.join(HERE, "..", "assets", "dfm-squeeze.js"), "w").write(js)
print(len(js), "bytes")
