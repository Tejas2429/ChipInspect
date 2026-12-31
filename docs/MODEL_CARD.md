# Model and dataset card

## PCB detector

- Task: six-class bounding-box detection on binarized PCB scans.
- Data: original DeepPCB, research use only, 1,500 tested/template pairs; upstream includes manually added defects.
- Labels: open, short, mousebite, spur, spurious copper, pin hole. All original class IDs map explicitly to zero-based training IDs.
- Split: 752 training, 248 validation, original 500 official test. Train and validation source folders are separate. Official test source folders overlap trainval, so unseen-board generalization is not established.
- Normal-inclusive follow-up totals: 1,504 training images, 496 validation images, and 1,000 inspected benchmark images, counting the matching clean templates as empty-label negatives.
- Exact duplicate tested-image hashes are rejected during preparation. Source-board identities and near-duplicate crop relations are not fully known.
- Initialization: COCO-pretrained YOLO11n. The local CPU experiment uses 416-pixel images, frozen first ten modules, batch 8, seed 42 and bounded training. Best weights are selected by validation. The corresponding training `args.yaml` and checkpoint remain in ignored local runs.
- Operating threshold: maximum validation F2 at class-aware IoU 0.5, among a fixed set of candidate confidence thresholds. No threshold is selected using the official test set.
- Follow-up: an initial positive-only model had 63.6% clean-template false alarms. Clean template negatives were then added within existing splits and the model was warm-started for four further epochs. Follow-up calibration includes normal validation images and seeks a normal-validation false-reject rate at or below 10%. Because the initial test result informed this change, subsequent scores are an inspected benchmark, not a fresh independent holdout. The initial report is retained separately.
- Evaluation: standard mAP@0.5 and mAP@0.5:0.95 plus operating-threshold precision/recall and per-class counts. Published DeepPCB IoU-0.33 numbers have a different definition.
- Clean images: curated reference templates are a proxy, not a representative factory clean-board sample. A model can perform well on defective scans while falsely rejecting real clean boards.
- Limitations: tiny defects, source-board overlap, synthetic defects, nonrepresentative lighting/optics, no camera calibration, no production acceptance validation. RGB phone images and wafer microscope images are outside demonstrated scope.

## Subsequent clean-image check and rejected fine-tune

The accepted model below remains installed. A controlled two-epoch, freeze=5 AdamW fine-tune on small-defect-balanced original positives plus unused adaptation images failed validation and fresh acceptance. On a new paired 512-image AOI holdout: accepted model recall 39.62%, precision 92.88%, 19 false boxes; fine-tuned candidate recall 31.63%, precision 86.46%, 31 false boxes. The rejected weights remain separate and no test-driven retuning was performed.

External normal-PCB evaluation is now available from author-labeled VisA images (CC BY 4.0): development PCB1/2, final PCB3/4. On 100 final normal images, the retained model flagged 2 images (2.00%, image-level Wilson 95% interval about 0.55%–7.00%); candidate 0/100 (upper interval about 3.70%). Clean-only flags cannot establish VisA defect sensitivity, and these are different-camera images rather than target-domain clean-board certification. Target-camera FPR remains unmeasured. [Full results](NEXT_BATCH_RESULTS.md).

## Accepted AOI recall verifier

The installed AOI bundle now adds a real-AOI crop verifier (same NumPy 592-feature schema, ExtraTrees 160 trees) fitted on the original 5,120 AOI training images/crops only: 26,947 examples, 17,584 positive and 9,363 negative. Labels come from training GT/jitter, class-correct proposals and hard negatives/annotation-free ROIs; no clean template is used at inference. The original YOLO weights are unchanged. Selection uses the extended 1,024-image validation set and 412 proxy crops, trying sizes 320/416 with validation-frozen class thresholds. Selected size 416; thresholds 0.65/0.725/0.50/0.55/0.575, with pin_hole disabled. Scores are sqrt(detector confidence * verifier probability), an uncalibrated ranking score.

On a new 485-image holdout excluding all previously tested groups: box recall 34.95% -> 38.50%, precision 82.74% -> 92.38%, false boxes 39 -> 17, images with false boxes 34 -> 16, ROI proxy flags 0/200 -> 0/200. Images with at least one correctly matched shared defect increased 150/288 -> 157/288. An earlier resolution-only candidate was rejected for increased fresh false alarms and never installed. That failed test informed a new experiment with a separate untouched final set; it was not used for verifier fitting or threshold calibration. [Full report](aoi-verifier-v3-comparison.md).

The no-increase result is empirical on this finite same-collection holdout; physical-board identity is unavailable. Clean-board FPR remains unmeasured, crops are proxies, four native types and pin_hole remain unsupported, and all outcomes require review. This is not production acceptance validation. The baseline bundle is retained under `artifacts/models/aoi_before_recall_v2`.

## AOI-specific training baseline

Separate bundle: `artifacts/models/aoi`; serving mode: `aoi`. Fine-tuned the DeepPCB YOLO11n checkpoint on 4,096 raw RGB DsPCBSD+ photographs plus 1,024 annotation-free ROI proxy negatives, eight CPU epochs at 320 pixels with the first ten modules frozen. Validation uses 512 full photographs plus 202 ROI proxies. No DeepPCB patch verifier is reused. Validation selected the checkpoint and confidence threshold 0.4; the frozen metadata records source/training/data checksums and the complete threshold sweep.

The fresh final set contains 512 full photographs with 570 shared-class boxes and 203 ROI proxies. Its groups exclude all previous external-test groups, training and validation groups. Physical board identity is not known, and this is the same source collection as the training data. On paired final inputs: AOI recall 36.49%, precision 83.87%, 40 false boxes (0.078/image), versus current raw baseline recall 0.53%, precision 2.97%, 98 false boxes (0.191/image). The fixed binarized baseline has recall 8.42%, precision 20.17%, 190 false boxes. Crop-proxy flags were 0/203 for AOI, 1/203 for raw baseline and 22/203 for binarized baseline. AP50 was 63.15% for AOI using the project's 101-point evaluator at proposal floor 0.05.

Five shared classes only: open, short, mousebite, spur and spurious_copper. Checkpoint compatibility retains the six-class head, but pin_hole outputs are explicitly disabled. Four other source classes are out of scope and cannot establish full inspection coverage. All AOI outcomes require review. No verified full-board clean-image FPR is available; annotation-free crops are only proxies. Model quality remains inadequate for factory acceptance. [Protocol, full comparison and limitations](aoi-training-comparison.md).

## Original model external domain check

The frozen previous and improved models were evaluated on a separate author-collected DsPCBSD+ dataset, with no detected image overlap against DeepPCB. Raw final recall was 1.15% and 1.54%, respectively, on 512 photographs and five shared classes at IoU 0.5. This demonstrates a serious transfer failure despite the DeepPCB improvement. Diagnostic-only Otsu preprocessing was also evaluated, but remains an offline experiment. No external weight training or threshold calibration occurred. Clean-image false-alarm rate cannot be measured because no verified clean external images are available. Four source classes are unsupported, including hole breakout, which must not be mapped to pin_hole. Complete results and limitations: [external-comparison.md](external-comparison.md).

Inputs with dimensions different from 640 x 640 or mostly nonbinary tones now force `review_required` in YOLO mode. These are conservative heuristics, not a general domain detector. Automatic factory acceptance remains unsupported.

## OpenCV reference baseline

Requires a matching aligned reference at exactly the same dimensions. It thresholds absolute grayscale difference and groups connected pixels, ignoring components below eight pixels. Outputs are class-agnostic differences, not semantic defect probabilities. Motion, misalignment and normal edge variation cause false positives. Its extra clean-reference input is disclosed in comparisons. Identical-reference false alarms are a trivial sanity check, not a robustness benchmark.

## Normal patch bank

Compact ResNet18 layer2 patch features with local averaging, random patch sampling, and nearest-neighbor distances. This differs from full PatchCore, including its coreset selection and score weighting, and must not inherit paper results. The local experiment fits on 80 normal PCB templates and sets a threshold from 24 independent normal validation templates at the 99th percentile of image maximum patch distances. The chosen samples span the available source split.

Anomaly evaluation on DeepPCB uses normal templates versus tested defective images. Pixel evaluation derives a paired-difference mask proxy and samples pixels with a fixed seed; these are not official segmentation ground-truth masks. Report these definitions alongside results. A separate MVTec component experiment requires separately acquired noncommercial data and its own fitted artifact/evaluation.

The executed local anomaly trial scored image AUROC 0.50488 and defective-image recall 0.028 at its normal-validation threshold. It did not meaningfully discriminate defective PCB images. Keep this method experimental: API outcomes always require review. Its heatmap and artifact pipeline are implemented, but its PCB inspection quality is inadequate. The independently trained supervised YOLO detector is the primary model.

## Intended use

The installed follow-up uses the same YOLO weights plus a CPU patch verifier and class-specific score thresholds. On the same inspected 1,000-image benchmark, recall increased from 0.5669 to 0.6538, precision from 0.8927 to 0.9215, and clean-template false alarms decreased from 0.1100 to 0.0240. The verifier uses 592 local appearance/class features and ExtraTrees, fitted on training crops and mined training negatives only. No clean reference is supplied at inference. Thresholds and the candidate were frozen on validation before the paired comparison. See `recall-comparison.json` for the full protocol and per-image outcomes; its 101-point AP implementation and proposal floor differ from the earlier Ultralytics-only AP report. These results remain a previously inspected development benchmark, not proof of independent or production performance.

Learning, noncommercial research where data terms permit, demonstrations and a software/ML portfolio. Detection confidence is not calibrated probability. No defect detected is not a defect-free certificate. Production use, wafer inspection, electrical testing, metrology and automatic conveyor rejection are not validated. Always preserve human review and obtain appropriate deployment/data/model rights.

See `docs/benchmark.json`, `docs/anomaly-benchmark.json` and `docs/VALIDATION.md` for actual measured results after execution, rather than substituting targets for evidence.
