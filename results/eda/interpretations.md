# EDA interpretations

Written from `results/eda/eda_stats.json` and the figures in `results/eda/` (Colab run of `notebooks/01_eda.ipynb`, bundle commit 75152d7, 2026-11-30).

## Schema and missing values
The five indexes have 1,024 (CocoGlide) to 120,000 (CIFAKE) records, 191,966 in total. No record is missing a path, label, generator or size. Empty values appear only where a field does not apply: `jpeg_quality` is empty for PNG/TIFF files (all 17,500 original-GenImage fakes, all 7,491 CASIA authentic PNGs, 3,059 CASIA TIFFs, all of CocoGlide), mask fields are empty for real images, and `error` is empty because no file failed to open.

## Record counts
CIFAKE is perfectly balanced (50k/50k train, 10k/10k test), and the original Tiny GenImage is balanced within every generator subset (2,500 real + 2,500 fake). The unbiased version is not: one shared pool of 5,828 real images faces 7 × 2,500 = 17,500 fakes (1 : 3), so Phase 3 must balance classes (sub-sampling or class weights) and split the real pool once across generators. CASIA has 7,491 authentic vs 5,123 tampered images (3,295 copy-move, 1,828 splicing); CocoGlide has 512 real + 512 inpainted.

## Integrity
All 191,966 images decoded without error and every tampered image has a mask. CASIA has two small mask problems: 17 masks whose size differs from their image and 12 masks with more than two grey levels. Phase 4 will therefore binarise masks at 127 and resize them to the image with nearest-neighbour interpolation; CocoGlide masks are clean.

## Resolution
Every generator produces exactly one image size (BigGAN 128², ADM/GLIDE/VQDM 256², SD 1.5/Wukong 512², Midjourney 1024² for 99.9 %+ of files), while real images vary. In the unbiased set the real photos were size-filtered to 450–500 px per side, so **image size alone separates real from every generator**; in the original set real sizes span 34 to 4,786 px. Models must therefore see a fixed-size crop (not the whole resized image), otherwise they can learn the size/resampling shortcut. CASIA (most often 384×256) and CocoGlide (all 256×256) show no size difference between classes.

## File format and JPEG quality
In the original Tiny GenImage the shortcut is total: 100 % of fakes are PNG and 100 % of real images are JPEG (70 % at quality 96, the rest spread over many qualities, most often 75, 80, 90 and 92). The unbiased version removes it: all 23,328 files are JPEG with exactly the IJG quality-96 table. A classifier trained on the original version can reach high accuracy just by detecting JPEG compression, which is what the bias experiment in Phase 3 will test. In CASIA the authentic images are PNG (converted by the Kaggle uploader) while tampered ones are TIFF (3,059) or JPEG (2,064, ≈q94 with non-IJG tables), so image-level scores on CASIA must be read with care.

## Colour statistics
On CIFAKE the colour cue is strong: fakes are more saturated (median 0.36 vs 0.26), have a second mode of nearly grey images, and many pure-black pixels (≈5 % of blue values are 0), while real CIFAR-10 images have more clipped highlights at 255. On the unbiased GenImage the differences are small (median saturation 0.30–0.36 for generators vs 0.32 for real; brightness 0.51–0.57 vs 0.52), so colour alone will not solve this dataset. SD 1.5 and Wukong have visibly narrower brightness distributions than real photos.

## Frequency spectra
Every generator has less high-frequency energy than real photos (outer-ring mean difference −0.28 for Wukong to −1.87 for GLIDE, in log-magnitude), and BigGAN shows a regular grid of peaks, the classic up-sampling fingerprint. Part of the gap reflects content scale (a 128-px crop is the whole BigGAN image but a small part of a 1024-px Midjourney image), so the spectrum mixes generator traces with resolution. CIFAKE shows the opposite sign: its fakes have *more* high-frequency energy than the blurry 32-px CIFAR-10 photos. This motivates the FFT branch of the custom Model C.

## Sample grids
Fakes are hard to spot by eye at thumbnail size; obvious tells are rare (garbled text, odd anatomy). Generators differ in style: Midjourney favours centred, studio-like objects on plain backgrounds, while BigGAN images are small and texture-heavy. CIFAKE images are so small that real and fake are nearly impossible to tell apart visually.

## Tampered image / mask triplets
CASIA tampering is mostly a small object pasted in (splicing) or a region copied within the same image (copy-move), with clean, object-shaped masks. CocoGlide inpaints whole COCO objects, so its masks are larger and blob-like and the inpainted content is visually plausible. The two datasets differ in both the size and the nature of the manipulation, which is why the CocoGlide test is a real cross-domain test.

## Mask-area ratio
CASIA forgeries are small: median tampered area 3.1 % of the image, 61.5 % of masks cover less than 5 % and 21.9 % less than 1 % (copy-move median 2.3 %, splicing 6.2 %). With ~97 % background pixels, plain BCE is dominated by easy negatives; this motivates the Dice + Focal loss in Phase 4. CocoGlide regions are much larger (median 16.0 %, none below 1 %, 16.4 % above 50 %), a second distribution shift for the cross-dataset test.

## Outliers and duplicates
Extreme sizes are only in the original GenImage real images (34 px to 4,786 px). CASIA has 487 near-empty masks (< 0.5 %) and 4 near-full masks (> 90 %); the near-full examples look inverted (white background, black object) and will be checked/handled in Phase 4. pHash (Hamming 0) finds 1,355 duplicate groups in CIFAKE, 381 of them shared between the official train and test split (all same-label), and 533 CASIA groups that contain both an authentic and a tampered image, as expected because tampering changes only a small region. pHash also produces false matches on flat, dark images (e.g. a BigGAN spider and an SD 1.5 golf ball), so duplicates are treated as candidates. 693 real images appear in both GenImage versions, so the bias experiment must test on real images used by neither training set.

## CASIA source images and mask versions
The 5,123 tampered images come from only 1,964 authentic sources; just 5.4 % of sources are used once and one source is used 44 times. A random split would put the same scene in train and test, so Phase 4 splits by connected groups of source images (plus pHash duplicates among the 7,491 authentic images: 196 groups); the Hugging Face train/validation split is not used because 53 duplicate groups cross it. The HF masks we use and the Kaggle-upload masks are identical (median IoU 1.0 on 300 images, none below 0.9, 298/300 same size).

## Key findings and consequences for the next phases
1. **Format shortcut (original Tiny GenImage):** fake = PNG, real = JPEG for 100 % of files → bias experiment in Phase 3.
2. **Size shortcut (both GenImage versions):** each generator has one fixed size; unbiased real images are 450–500 px →
   train/test on fixed-size crops (no full-image resize), report it as a remaining bias.
3. **Class imbalance (unbiased GenImage):** 5,828 real vs 17,500 fake, one shared real pool → balance and split it once.
4. **Leakage:** CIFAKE has 381 duplicate groups across its official train/test split; CASIA sources are reused up to 44
   times → de-duplicate CIFAKE test checks, and split CASIA by source-image groups.
5. **Small masks (CASIA median 3.1 %):** Dice + Focal loss; evaluate by mask-area bucket. CocoGlide masks are much larger.
6. **Data quality:** 0 unreadable files; 17 CASIA masks with the wrong size and 12 non-binary → resize (nearest) and binarise.
