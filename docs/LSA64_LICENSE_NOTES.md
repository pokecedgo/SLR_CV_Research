# LSA64 — license and what it permits

Read before downloading. Source: <https://facundoq.github.io/datasets/lsa64/>
(checked 2026-12-10).

## License

**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC BY-NC-SA 4.0).** Quoting the dataset page:

> This work is licensed under a Creative Commons
> Attribution-NonCommercial-ShareAlike 4.0 International License.

## What it allows for this project

| | |
|---|---|
| Academic / educational / personal research use | **Allowed** — explicitly, "without restrictions" |
| Publishing results, accuracy numbers, plots | **Allowed** with attribution |
| Commercial use of the data or anything derived from it | **Prohibited** (NC) |
| Redistributing the dataset or derivatives | **Allowed only** under the same CC BY-NC-SA 4.0 license (SA), with citation |
| Attribution | **Required** — cite the website or the original article |

So this study (a non-commercial lab project) is squarely within the license.

## Consequences this repo actually enforces

1. **No data is ever committed or uploaded.** `.gitignore` excludes `data/`,
   including raw videos and extracted keypoints. The GitHub repo is private and
   carries code only. This is both your instruction and the conservative
   reading of SA: extracted keypoints are arguably a derivative work, so
   publishing them would drag the share-alike obligation onto them.
2. **Extracted keypoints are derivatives.** If you ever publish the `.npz`
   keypoints (e.g. as a supplementary artifact), they must ship under
   CC BY-NC-SA 4.0 with the LSA64 citation. Keeping them local avoids the
   question entirely.
3. **Code is separable.** The code in this repo is yours and is not a
   derivative of the dataset; SA does not reach it.
4. **A note on privacy research specifically.** LSA64's signers are identifiable
   people who consented to a sign-language dataset. This project trains
   signer-identification models on them, which is the point of measuring the
   privacy risk — but it is a reason to keep every signer-ID model and its
   embeddings local, and to report only aggregate metrics. No per-signer
   identification result should be published in a way that singles out an
   individual participant.

## Required citation

```bibtex
@Article{Ronchetti2016,
  author  = {Ronchetti, Franco and Quiroga, Facundo and Estrebou, Cesar
             and Lanzarini, Laura and Rosete, Alejandro},
  title   = {LSA64: A Dataset of Argentinian Sign Language},
  journal = {XX II Congreso Argentino de Ciencias de la Computaci\'on (CACIC)},
  year    = {2016}
}
```

## Available versions

| Version | Size | Contents | Suitable here? |
|---|---|---|---|
| Raw | 1.9 GB | 3200 videos, 1920×1080 @ 60fps, untrimmed | Yes |
| **Cut** | **1.5 GB** | Same videos, temporally segmented — idle frames at start/end removed | **Yes — preferred** |
| Preprocessed | 800 MB | A MATLAB file of *hand positions* plus per-hand cropped videos | **No** — no full frames, so MediaPipe Holistic cannot recover face or body landmarks |

The "cut" version is preferred: isolated-sign recognition wants the sign, not
the idle frames, and it is smaller. Note the dataset page's Google Drive links
for the raw and cut versions appear to point at the **same** file ID, which
looks like an error on the page; the Mega links differ. Verify the file you
receive has 3200 videos before trusting it.

## Third-party code reused

`tests/reference/islr_landmark_subsets.py` is vendored from
[danielelvs/islr-subset](https://github.com/danielelvs/islr-subset) (MIT), kept
verbatim so our subset indices can be tested against the published source. Its
license is at `tests/reference/islr-subset-LICENSE`.
