# SCOPE-Depth

PyTorch model definitions for monocular depth estimation. SCOPE-Depth
combines semantic information with the geometry of three plane families.
XY planes face the camera, XZ planes represent horizontal surfaces, and
YZ planes represent lateral surfaces.

## Architecture

- [ResNet encoder](networks/resnet_encoder.py) extracts image features at multiple resolutions.
- [SegFormer backbone](networks/segformer_backbone.py) supplies per-pixel semantic class scores to the semantic gate.
- [SemanticPlaneGate](networks/depth_decoder.py) maps class probabilities to a bias for each plane family.
- [CrossPlaneAttention](networks/depth_decoder.py) uses agreement in disparity to refine scores across plane families.
- [DepthDecoder](networks/depth_decoder.py) combines the plane probabilities and disparities into a dense depth map.

The decoder also supports adaptive disparity ranges, learned oblique
planes, and residual offsets. Shared convolution and geometry operations
are in [layers.py](layers.py).

## Dependencies

Use Python 3.11 in a virtual environment and install the dependencies
from the repository root.

```sh
python -m pip install -r requirements.txt
```

The repository contains model definitions only. Weights are separate.

## Acknowledgements and license

The model builds on [PlaneDepth](https://arxiv.org/abs/2210.01612)
by Ruoyu Wang, Zehao Yu and Shenghua Gao, [Monodepth2](https://github.com/nianticlabs/monodepth2)
and [FAL-net](https://github.com/JuanLuisGonzalez/FAL_net).

Modified files include `layers.py`, `networks/__init__.py`,
`networks/resnet_encoder.py`, `networks/denseaspp.py`,
`networks/depth_decoder.py`, `networks/segformer_backbone.py`,
`networks/fal_net.py`, `networks/plade_net.py`, `requirements.txt`,
`.gitignore` and this README.

“Digging Into Self-Supervised Monocular Depth Estimation, by C. Godard,
O. Mac Aodha, M. Firman, G. Brostow, arXiv:1806.01260”.

Copyright © Niantic, Inc. 2018. All rights reserved.
See [LICENSE](LICENSE) and the copyright notices in the source files.
