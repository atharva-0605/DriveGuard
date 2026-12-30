
# Datasets & Attribution

DriveGuard uses public datasets and curated images for computer vision evaluation.

Downloaded datasets are stored in `evaluation/data/` and excluded from Git. Personal biometric profiles and user recordings are not included in the repository.

## Public Datasets

| Dataset | Samples | Usage | Source |
| --- | --- | --- | --- |
| AT&T / ORL Faces | 400 images, 40 subjects | Face detection, recognition, and landmark extraction | [Download](https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip) |
| COCO128 | 128 images | Object detection and phone detection evaluation | [Download](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) |

- **AT&T / ORL Faces:** Academic and non-commercial evaluation, with attribution to AT&T Laboratories Cambridge.
- **COCO128:** COCO images and annotations obtained through Ultralytics. Individual image licensing terms apply.

## Wikimedia Commons Images

Curated images were used for phone detection tuning, held-out evaluation, portrait robustness, and missing-driver detection.

| Image | License |
| --- | --- |
| Cell phone use while driving.jpg | CC BY-SA 2.5 |
| A man using a cell phone to take a photo.jpg | CC BY 4.0 |
| Cell phone Sagem my202X ubt.jpeg | CC BY 4.0 |
| Cell phones 2005.jpg | CC BY 4.0 |
| Talking on iPhone 6.jpg | CC BY-SA 4.0 |
| 2009-05-03 Man talking on cell phone in parking lot.jpg | CC BY-SA 4.0 |
| Connetions.jpg | CC BY-SA 4.0 |
| Wyręba, Poland (Unsplash).jpg | CC0 |
| Talking on a Sony Xperia Z Ultra.jpg | CC BY 2.0 |
| Hand held phone in car.JPG | CC BY-SA 3.0 |
| Hombre hablando por télefono en el MAM (Uy).jpg | CC BY-SA 4.0 |
| DJ ICE MAN.jpg | CC BY-SA 3.0 |
| Driving console of Dennis Alexander double decker bus.jpg | CC BY-SA 3.0 |
| Driving school, Oberursel (LRM 20231209 100804).jpg | CC BY-SA 4.0 |

An additional 14 Wikimedia Commons images were used for tuning and negative samples.

Source metadata is recorded locally in `evaluation/data/driver_phone_samples/sources.json`.

Images are subject to their respective licenses and attribution requirements.

## Evaluation Scope

Large fatigue video datasets, including YawDD and NTHU-DDD, were not used.

Fatigue, attention, liveness, risk scoring, and alert behavior were evaluated through controlled scenarios and automated tests.

See [Testing & Evaluation](../docs/evaluation.md) for results and reproduction commands.
