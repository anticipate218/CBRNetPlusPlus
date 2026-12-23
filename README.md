# CBRNet++

Official repository of **CBRNet++: Error-Routed Geometric and Wavelet Detail Refinement for High-Precision Building Extraction From Remote Sensing Imagery** (manuscript in preparation).

![Overview of CBRNet++](assets/overview.png)

A PVT-v2-B2 encoder with a global-context pyramid decoder (semantic path) and an orthonormal Haar detail stream (detail path) feed a coarse mask head, a truncated signed-distance head and an error router. The pixels the router ranks highest, 1/32 of the image, are then re-predicted by a point-wise MLP.

## Qualitative comparison

![Magnified comparison on WHU, Massachusetts and Inria](assets/qualitative.jpg)

Circles magnify the two places in each tile where the methods disagree most. White tint: correct building pixels; red: false positives; blue: missed pixels; yellow: true outline. The tiles shown are ones on which CBRNet++ has the highest Boundary IoU among the compared methods.

## Outline accuracy

![Predicted outlines coloured by their distance to the true outline](assets/boundary.jpg)

Each predicted outline is coloured by its distance to the true outline, on further tiles chosen by the same rule.

## Inside the network

![Internal maps of CBRNet++](assets/modules.jpg)

Haar detail response, predicted signed distance, router score, the pixels chosen for refinement, the correction applied to them, and the errors before and after refinement.

---

† This baseline still comes from a first training round with weaker settings than ours on at least one dataset. It is being re-trained and the figures will be updated.

Code, trained weights and evaluation scripts will be released here.
