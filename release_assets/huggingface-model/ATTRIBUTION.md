# Attribution for World Model Recovery adapters

The adapter weights in this repository are distributed under Creative Commons
Attribution 4.0 International (CC BY 4.0). Copyright 2026 World Model Recovery
contributors. Preserve this attribution, the license link and the description
of modifications when sharing the adapters or adaptations of them.

## DINO-WM pretrained model and source

- Original work: DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning.
- Authors and citation: [paper record](https://arxiv.org/abs/2411.04983).
- Code: [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm), revision 0a9492fa12044b852ae9e001cc74604b79c8bb0c.
- Code license: MIT, copyright 2025 gaoyuezhou.
- Weight source: [official OSF release project](https://osf.io/bmw48/), whose project license is CC BY 4.0 as checked on 2026-12-02.
- Checkpoint SHA256: e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5.

The original pretrained weights, decoder and source are not redistributed in
this adapter repository. The project downloads the pinned official weights from
their original host. The adapter bundle does not change upstream licensing.

## DINOv2 encoder

- Original work and authors: [DINOv2](https://github.com/facebookresearch/dinov2).
- Source revision: 7764ea0f912e53c92e82eb78a2a1631e92725fc8.
- Code license: Apache License 2.0; preserve the original notices and applicable terms.
- Encoder: official DINOv2 ViT-S/14, used frozen.
- Encoder SHA256: b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9.

No encoder weights are included here.

## Adaptation performed by this project

World Model Recovery contributors trained rank-4 LoRA residual matrices on the
action-conditioned transition predictor. The v1 recipes optimize one-step
prediction; v2 adds a second autoregressive prediction and a motion-weighted
continuation. There are 235,392 trainable parameters per adapter. The base model,
visual encoder and simulator are not replaced or pretrained by this project.

The GitHub project source is separately licensed MIT. The model-card license
applies to the distributed adapter weights. This is a research preview with
inconclusive v2 improvement; no endorsement by the upstream authors is implied.

CC BY 4.0 legal terms: https://creativecommons.org/licenses/by/4.0/legalcode
