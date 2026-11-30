# Literature review: label-efficient classification of retinal and skin-lesion images with foundation models

Review type: narrative (scoping) review, not a systematic review. No meta-analysis.
Written: 2026-11-30, before any experiment in this repository.
Sources: PubMed, Europe PMC, Crossref and the arXiv API, searched on 2026-11-30 (see "Search log"). Each reference was checked against its record in Crossref or arXiv. Where only an abstract was read, the text below states only what the abstract states.
Evidence labels: **High** means several independent sources agree. **Medium** means one well-documented source. **Low** means a preprint, a single abstract or an inference.

## 1. Question

With few and imbalanced labels, how much do pretrained foundation models for retinal images (RETFound), biomedical images and text (BiomedCLIP) and general self-supervised learning (DINOv2) improve disease grading and skin-lesion classification over ImageNet transfer? Do their representations highlight clinically meaningful regions? Does class-conditional generative augmentation help minority classes? The data are the 224 x 224 and 64 x 64 versions of RetinaMNIST (diabetic retinopathy grades) and DermaMNIST (seven pigmented-lesion classes).

## 2. Label-efficient classification and transfer

Transfer from ImageNet is the default starting point in medical imaging. Raghu et al. found, on two large medical tasks, that transfer gave little benefit over training from scratch and that small, lightweight networks performed comparably to standard ImageNet architectures [1]. Azizi et al. reported a gain from self-supervised pretraining: self-supervised learning on ImageNet, followed by further self-supervised learning on unlabelled images from the target domain, improved dermatology and chest X-ray classification [2]. A later study from the same group addresses data-efficient generalisation for diagnostic imaging [3]. Cheplygina et al. survey semi-supervised, multi-instance and transfer learning in medical image analysis [4]. These sources point in different directions on whether generic transfer helps. The answer appears to depend on the task, the data size and the pretraining objective. **Confidence: medium.**

The choice between a frozen backbone and full fine-tuning matters most when labels are scarce. Kumar et al. report that fine-tuning gave on average 2 % higher accuracy in distribution and 7 % lower accuracy out of distribution than linear probing, over ten distribution-shift datasets, none of them medical [5]. Dutt et al. evaluate 17 parameter-efficient fine-tuning methods on six medical datasets and report that these methods work well, particularly in low-data regimes [6]. This repository therefore reports a linear probe and full fine-tuning side by side at every label fraction. **Confidence: medium** (non-medical evidence for the first claim, a preprint for the second).

## 3. Foundation models

**Retina.** RETFound is a masked autoencoder with a ViT-large encoder (24 blocks, embedding size 1,024), pretrained on ImageNet-1k and then on 904,170 colour fundus photographs and 736,442 OCT scans, without labels [7]. The sources of the fundus images are the Moorfields diabetic image dataset (90.2 %) and Kaggle EyePACS (9.8 %). The authors report AUROC of 0.943, 0.822 and 0.884 for diabetic retinopathy grading on APTOS-2019, IDRiD and MESSIDOR-2 after fine-tuning, with better results than ImageNet-supervised pretraining on these tasks. Their abstract also states that RETFound needs fewer labelled data. These numbers use full-resolution images and the authors' own splits. They should not be compared with results on the 224 x 224 MedMNIST images. DeepDRiD is not named among the pretraining sources in the text read for this review, so overlap with RetinaMNIST is not expected. This has not been checked at image level. The weights are published on Hugging Face under a CC BY-NC 4.0 licence, and access requires a login and acceptance of conditions. A retinal vision-language model, FLAIR, was trained on 38 open-access fundus datasets with 288,307 images [8]. Which datasets those are was not checked here, so contamination with DeepDRiD cannot be excluded for FLAIR. **Confidence: medium.**

**Biomedical vision-language.** BiomedCLIP is trained on fifteen million image-text pairs from scientific articles [9]. Its Hugging Face model card lists the MIT licence. Figures from articles that describe HAM10000 or DeepDRiD may be part of its training data. The fraction is unknown. **Confidence: low** for any claim about overlap.

**General self-supervised.** DINOv2 is pretrained on 142 million curated natural images [10, 11]. Its code repository and the small-model card list the Apache 2.0 licence. Huix et al. compared five natural-domain foundation models (SAM, SEEM, DINOv2, BLIP, OpenCLIP) on four medical datasets. DINOv2 consistently outperformed ImageNet pretraining. The other four models did not do so consistently [12]. Baharoon et al. evaluate DINOv2 on radiology benchmarks [11]. Moor et al. describe the wider idea of generalist medical models [13]. **Confidence: medium** that DINOv2 is a strong general baseline for classification.

**Dermatology.** PanDerm is a multimodal vision foundation model for clinical dermatology [14]. MONET is an image-text foundation model grounded in medical literature, described in its title as a route to transparent medical image AI [15]. Derm1M is a dataset of 1,029,761 dermatology image-text pairs covering over 390 skin conditions [16]. These models are not part of the planned comparison, because their weights, licences and input types (clinical photographs versus dermoscopy) were not verified for this work. **Confidence: low** for any claim about their availability.

## 4. Benchmarks and datasets

MedMNIST v2 is a collection of standardised, lightweight 2D and 3D biomedical classification datasets [17]. The MedMNIST+ benchmark re-evaluates CNNs and vision transformers across training schemes and input resolutions. Its abstract reports that efficient training schemes and modern foundation models are viable alternatives to end-to-end training, that higher resolution does not consistently help beyond a threshold, and that CNNs remain competitive with ViTs [18]. The abstract does not mention nested label fractions, calibration or interpretability. The full text was not screened for them.

**RetinaMNIST.** Per the MedMNIST package metadata (version 3.0.2), the data come from the DeepDRiD challenge, with 5 ordinal grades and 1,600 images: 1,080 for training, 120 for validation and 400 for testing, under a CC BY 4.0 licence in the MedMNIST release. The package describes the source training set as split 9:1 into training and validation, and the source validation set as the test set. DeepDRiD contains 2,000 regular fundus images from 500 patients and 256 ultra-widefield images from 128 patients [19]. That is about four regular images per patient. The package text does not say whether the 9:1 split respects patients. If it does not, the validation set can share patients with the training set, and validation scores are then optimistic. Patient overlap between training and test images was not checked, and the metadata needed for the check is not part of the MedMNIST arrays.

**DermaMNIST.** The data come from HAM10000: 10,015 dermoscopic images in 7 classes, split 7:1:2 into 7,007, 1,003 and 2,005 images, under CC BY-NC 4.0 [20]. Class counts in the source are nevus 6,705, melanoma 1,113, benign keratosis 1,099, basal cell carcinoma 514, actinic keratosis 327, vascular lesions 142 and dermatofibroma 115. The ratio of largest to smallest class is 58 to 1. Known issues, from the source paper:

- The image count does not equal the lesion count. The same lesion appears at different magnifications, angles or with different cameras.
- Only 53.3 % of cases are confirmed by histopathology. The rest rely on follow-up, expert consensus or confocal microscopy.
- Images come from two sites (Vienna and Queensland) with different devices.
- The source metadata table has a lesion identifier. Aggregate statistics computed from it for this repository (`data/leakage_ham10000.json`): 7,470 unique lesions, 1,956 of them with more than one image (up to 6), and 4,501 images (44.9 %) in such lesions.

The MedMNIST description does not mention grouping by lesion in its 7:1:2 split. If the split is by image, images of one lesion can fall into both training and test sets. A simulation of a random image-level 7:1:2 split on the metadata gives, on average, 35.1 % of test images with another image of the same lesion in the training split. This is a simulation of the risk. The real split could not be matched to lesions, because the MedMNIST arrays carry no identifiers. Cassidy et al. documented duplicate images within and between ISIC datasets, including duplicates across training and test sets [21]. The several images per lesion and the ISIC duplicate findings argue for a duplicate audit before any number from DermaMNIST is reported. Shortcut learning, where a model uses cues unrelated to the disease, is a general risk in medical imaging [22, 23]. **Confidence: high** for the facts taken from the dataset papers, **low** for the effect size of leakage in MedMNIST, which is not measured.

## 5. Class imbalance

Buda et al. compared oversampling, undersampling, two-phase training and thresholding on MNIST, CIFAR-10 and ImageNet, and used multi-class ROC AUC as the main metric because overall accuracy is misleading under imbalance [24]. Johnson and Khoshgoftaar survey the field for deep learning [25]. The class-balanced loss weights each class by an effective number of samples, (1 - beta^n) / (1 - beta), to account for diminishing returns of additional samples [26]. Focal loss down-weights well-classified examples [27]. Generative approaches to imbalance are surveyed by Sampath et al. [28]. For this work, accuracy is not a primary metric. Balanced accuracy, macro-F1 and macro one-vs-rest AUROC are. For ordinal retinal grades, quadratic weighted kappa applies [29]. At a 1 % label fraction the training subsets are tiny: 1 % of 1,080 is about 11 images for RetinaMNIST, and 1 % of 7,007 is about 70 for DermaMNIST, where the smallest class holds about 1 % of the data. Minority classes will have one or a few images, and results at this fraction will have wide seed-to-seed spread. **Confidence: high** for the methods, **medium** for how they behave at these sizes.

## 6. Calibration

Guo et al. found that modern neural networks are poorly calibrated and that temperature scaling, a one-parameter post-hoc fix, was effective on most of their datasets [30]. Nixon et al. describe flaws of the expected calibration error (ECE), the most popular metric, and study choices such as bin number, adaptive bins and class-conditional measures [31]. Two consequences follow for the experiments. ECE must be reported with its binning stated. Temperature scaling needs a labelled validation set, and at a 1 % training fraction a validation set of the full size would give the method more labels than the classifier has seen, so the validation size must be controlled. **Confidence: medium** (two preprints).

## 7. Interpretability

Grad-CAM produces class-specific localisation maps from gradients at a convolutional layer [32]. For vision transformers, attention rollout propagates attention across layers because raw attention weights mix information from layer to layer [33]. Chefer et al. propose relevance propagation for transformers as an alternative to attention maps [34]. The deletion and insertion metrics measure how a class score changes as the most salient pixels are removed or added [35].

Evidence on the reliability of saliency maps is mixed. Adebayo et al. found that some saliency methods are independent of both the model and the data, and that visual inspection alone can mislead [36]. Hooker et al. found that many popular methods give estimates of feature importance no better than a random assignment [37]. In health care, Ghassemi et al. argue that current approaches to explainable AI give false hope, and Rudin argues for interpretable models instead of post-hoc explanations of black boxes in high-stakes decisions [38, 39]. Concept-based methods tie predictions to human-defined concepts: TCAV quantifies the sensitivity of a prediction to a concept direction [40], and concept bottleneck models predict concepts first and the label second [41]. SkinCon provides expert concept annotations for skin images [42]. Neither MedMNIST dataset comes with concept labels or lesion masks. HAM10000 itself has lesion segmentation masks in its source release, but the MedMNIST package reads only images and labels from its arrays, so the original image identifiers that would allow matching are not available from it. Faithfulness measures (deletion and insertion) and sanity checks (randomising model weights) can be run on MedMNIST. Claims of "clinically meaningful regions" cannot be tested without region annotations. **Confidence: high** that faithfulness must be tested, **low** about how any of these methods will behave on 224 x 224 downsampled medical images.

## 8. Generative augmentation and evaluation

GANs [43] were used early for medical augmentation, for example liver lesion synthesis to improve a CNN classifier [44]. Diffusion models [45] improved on GANs for natural-image synthesis [46], and class-conditional generation can use classifier-free guidance [47]. Müller-Franzes et al. propose a latent diffusion model (Medfusion) and claim in their title that it beats GANs on medical images. Their experiments use 101,442 fundus images (AIROGS) and 191,027 chest radiographs (CheXpert), among others [48]. The fundus set is about 94 times larger than the RetinaMNIST training split of 1,080 images. Kazerouni et al. survey diffusion models in medical imaging [49]. Akrout et al. used text-to-image diffusion to augment a macroscopic skin-disease dataset [50]. No source screened here tests class-conditional diffusion on 64 x 64 dermoscopy or fundus images with fewer than 100 images in the minority class.

Small training sets raise a privacy and validity problem. Carlini et al. show that diffusion models memorise and emit training images, and that they are less private than GANs [51]. A model trained on 70 images may reproduce them, which would inflate any augmentation gain without adding information. A nearest-neighbour check of generated against training images is therefore needed.

Evaluation is the weaker part. The Fréchet Inception Distance (FID) compares Gaussian fits of Inception features [52]. Kynkäänniemi et al. show that FID responds strongly to the ImageNet classes present in the images and can be lowered without improving image quality [53]. For medical images, Woodland et al. found that ImageNet-based feature extractors gave rankings more consistent with human judgement than RadImageNet extractors on StyleGAN2 outputs [54]. FID uses 2,048-dimensional features. With a few hundred images per class the covariance estimate is unreliable. The kernel inception distance (KID) has an unbiased estimator [55] and is better suited to small classes. Neither measure shows whether a synthetic image is clinically plausible, or whether it helps a classifier. The downstream gain in balanced accuracy, with seeds, is the more informative test. **Confidence: medium.**

## 9. Related work on small retinal datasets

Earlier work on retinal disease classification from small datasets combined support vector machines with deep networks [56, 57], synthesised retinal symptom images with several generative models [58] and generated medical reports with visual explanations for retinal images [59]. The first two introduce their own clinical label collections (EyeNet and EyeNet2), so their reported accuracies are not comparable with results on the public benchmarks used here.

## 10. Gap

The sources screened contain no study that, under one protocol and on public data:

1. compares a retina-specific model (RETFound), a biomedical vision-language model (BiomedCLIP), a general self-supervised model (DINOv2) and ImageNet transfer, with frozen and fine-tuned backbones,
2. across nested, stratified label fractions with several seeds, on both a retinal grading task and a skin-lesion task,
3. reports imbalance-aware metrics, an ordinal metric and calibration,
4. tests the faithfulness of attention-based and gradient-based explanations against deletion, insertion and randomisation checks,
5. and tests class-conditional diffusion augmentation under label-fair training, where the generator sees no more labels than the classifier.

The search was limited (see below) and absence from it is weak evidence. The experiments in this repository are designed to fill this gap, with the data checks (patient or lesion leakage, duplicates) and the controls (label-fair generation, validation size matched to the training fraction) written down before training in `docs/experimental_protocol.md`. All results are reported with their uncertainty. No clinical claim is made.

## Search log

| Source | Date | Query (abridged) | Result use |
| --- | --- | --- | --- |
| Crossref API | 2026-11-30 | DOI lookup for each journal reference | 24 DOIs resolved and used for the bib (re-checked at the end of the session). Several first-guess DOIs resolved to unrelated papers or did not resolve; they were replaced or dropped, and no reference was kept on the basis of a guessed DOI |
| arXiv API | 2026-11-30 | `id_list` lookup for 35 preprints; an author query for related retinal work | titles, authors, years, journal references |
| Europe PMC | 2026-11-30 | DOI queries for abstracts and for the MedMNIST+ DOI; RETFound full text (PMC10550819) | abstract text, pretraining data counts |
| PubMed (E-utilities) | 2026-11-30 | author and topic queries on retinal imaging | no additional retinal imaging papers |
| Package metadata | 2026-11-30 | `medmnist` 3.0.2 `INFO` dictionary | split sizes, licences, source description |
| GitHub and Hugging Face APIs | 2026-11-30 | licence fields for RETFound, DINOv2, BiomedCLIP | licences, gated access |

Screening: titles and abstracts only, for all items. Full texts were read only for the HAM10000 data descriptor and the RETFound methods section. Inclusion: peer-reviewed or arXiv sources on the themes above. Exclusion: none recorded beyond relevance. Duplicates removed: 0 (the list was built by theme, not from a bulk search). This is a narrative review and does not claim systematic coverage.

## References

1. Raghu M, Zhang C, Kleinberg J et al. Transfusion: Understanding Transfer Learning for Medical Imaging. arXiv:1902.07208 (2019), preprint
2. Azizi S, Mustafa B, Ryan F et al. Big Self-Supervised Models Advance Medical Image Classification. arXiv:2101.05224 (2021), preprint
3. Azizi S, Culp L, Freyberg J et al. Robust and data-efficient generalization of self-supervised machine learning for diagnostic imaging. Nature Biomedical Engineering (2023). doi:10.1038/s41551-023-01049-7
4. Cheplygina V, de Bruijne M, Pluim JP. Not-so-supervised: A survey of semi-supervised, multi-instance, and transfer learning in medical image analysis. Medical Image Analysis (2019). doi:10.1016/j.media.2019.03.009
5. Kumar A, Raghunathan A, Jones R et al. Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. arXiv:2202.10054 (2022), preprint
6. Dutt R, Ericsson L, Sanchez P et al. Parameter-Efficient Fine-Tuning for Medical Image Analysis: The Missed Opportunity. arXiv:2305.08252 (2023), preprint
7. Zhou Y, Chia MA, Wagner SK et al. A foundation model for generalizable disease detection from retinal images. Nature (2023). doi:10.1038/s41586-023-06555-x
8. Silva-Rodríguez J, Chakor H, Kobbi R et al. A Foundation Language-Image Model of the Retina (FLAIR): Encoding Expert Knowledge in Text Supervision. arXiv:2308.07898 (2023), preprint
9. Zhang S, Xu Y, Usuyama N et al. A Multimodal Biomedical Foundation Model Trained from Fifteen Million Image–Text Pairs. NEJM AI (2025). doi:10.1056/AIoa2400640
10. Oquab M, Darcet T, Moutakanni T et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193 (2023), preprint
11. Baharoon M, Qureshi W, Ouyang J et al. Evaluating General Purpose Vision Foundation Models for Medical Image Analysis: An Experimental Study of DINOv2 on Radiology Benchmarks. arXiv:2312.02366 (2023), preprint
12. Huix JP, Ganeshan AR, Haslum JF et al. Are Natural Domain Foundation Models Useful for Medical Image Classification? arXiv:2310.19522 (2023), preprint
13. Moor M, Banerjee O, Abad ZSH et al. Foundation models for generalist medical artificial intelligence. Nature (2023). doi:10.1038/s41586-023-05881-4
14. Yan S, Yu Z, Primiero C et al. A multimodal vision foundation model for clinical dermatology. Nature Medicine (2025). doi:10.1038/s41591-025-03747-y
15. Kim C, Gadgil SU, DeGrave AJ et al. Transparent medical image AI via an image–text foundation model grounded in medical literature. Nature Medicine (2024). doi:10.1038/s41591-024-02887-x
16. Yan S, Hu M, Jiang Y et al. Derm1M: A Million-scale Vision-Language Dataset Aligned with Clinical Ontology Knowledge for Dermatology. arXiv:2503.14911 (2025), preprint
17. Yang J, Shi R, Wei D et al. MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data (2023). doi:10.1038/s41597-022-01721-8
18. Doerrich S, Di Salvo F, Brockmann J et al. Rethinking model prototyping through the MedMNIST+ dataset collection. Scientific Reports (2025). doi:10.1038/s41598-025-92156-9
19. Liu R, Wang X, Wu Q et al. DeepDRiD: Diabetic Retinopathy—Grading and Image Quality Estimation Challenge. Patterns (2022). doi:10.1016/j.patter.2022.100512
20. Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data (2018). doi:10.1038/sdata.2018.161
21. Cassidy B, Kendrick C, Brodzicki A et al. Analysis of the ISIC image datasets: Usage, benchmarks and recommendations. Medical Image Analysis (2022). doi:10.1016/j.media.2021.102305
22. Geirhos R, Jacobsen JH, Michaelis C et al. Shortcut learning in deep neural networks. Nature Machine Intelligence (2020). doi:10.1038/s42256-020-00257-z
23. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. Nature Machine Intelligence (2021). doi:10.1038/s42256-021-00338-7
24. Buda M, Maki A, Mazurowski MA. A systematic study of the class imbalance problem in convolutional neural networks. Neural Networks (2018). doi:10.1016/j.neunet.2018.07.011
25. Johnson JM, Khoshgoftaar TM. Survey on deep learning with class imbalance. Journal of Big Data (2019). doi:10.1186/s40537-019-0192-5
26. Cui Y, Jia M, Lin TY et al. Class-Balanced Loss Based on Effective Number of Samples. arXiv:1901.05555 (2019), preprint
27. Lin TY, Goyal P, Girshick R et al. Focal Loss for Dense Object Detection. 2017 IEEE International Conference on Computer Vision (ICCV) (2017). doi:10.1109/ICCV.2017.324
28. Sampath V, Maurtua I, Aguilar Martín JJ et al. A survey on generative adversarial networks for imbalance problems in computer vision tasks. Journal of Big Data (2021). doi:10.1186/s40537-021-00414-0
29. Cohen J. Weighted kappa: Nominal scale agreement provision for scaled disagreement or partial credit. Psychological Bulletin (1968). doi:10.1037/h0026256
30. Guo C, Pleiss G, Sun Y et al. On Calibration of Modern Neural Networks. arXiv:1706.04599 (2017), preprint
31. Nixon J, Dusenberry M, Jerfel G et al. Measuring Calibration in Deep Learning. arXiv:1904.01685 (2019), preprint
32. Selvaraju RR, Cogswell M, Das A et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. 2017 IEEE International Conference on Computer Vision (ICCV) (2017). doi:10.1109/ICCV.2017.74
33. Abnar S, Zuidema W. Quantifying Attention Flow in Transformers. arXiv:2005.00928 (2020), preprint
34. Chefer H, Gur S, Wolf L. Transformer Interpretability Beyond Attention Visualization. arXiv:2012.09838 (2020), preprint
35. Petsiuk V, Das A, Saenko K. RISE: Randomized Input Sampling for Explanation of Black-box Models. arXiv:1806.07421 (2018), preprint
36. Adebayo J, Gilmer J, Muelly M et al. Sanity Checks for Saliency Maps. arXiv:1810.03292 (2018), preprint
37. Hooker S, Erhan D, Kindermans PJ et al. A Benchmark for Interpretability Methods in Deep Neural Networks. arXiv:1806.10758 (2018), preprint
38. Ghassemi M, Oakden-Rayner L, Beam AL. The false hope of current approaches to explainable artificial intelligence in health care. The Lancet Digital Health (2021). doi:10.1016/S2589-7500(21)00208-9
39. Rudin C. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence (2019). doi:10.1038/s42256-019-0048-x
40. Kim B, Wattenberg M, Gilmer J et al. Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV). arXiv:1711.11279 (2017), preprint. ICML 2018
41. Koh PW, Nguyen T, Tang YS et al. Concept Bottleneck Models. arXiv:2007.04612 (2020), preprint
42. Daneshjou R, Yuksekgonul M, Cai ZR et al. SkinCon: A skin disease dataset densely annotated by domain experts for fine-grained model debugging and analysis. arXiv:2302.00785 (2023), preprint
43. Goodfellow IJ, Pouget-Abadie J, Mirza M et al. Generative Adversarial Networks. arXiv:1406.2661 (2014), preprint
44. Frid-Adar M, Diamant I, Klang E et al. GAN-based synthetic medical image augmentation for increased CNN performance in liver lesion classification. Neurocomputing (2018). doi:10.1016/j.neucom.2018.09.013
45. Ho J, Jain A, Abbeel P. Denoising Diffusion Probabilistic Models. arXiv:2006.11239 (2020), preprint
46. Dhariwal P, Nichol A. Diffusion Models Beat GANs on Image Synthesis. arXiv:2105.05233 (2021), preprint
47. Ho J, Salimans T. Classifier-Free Diffusion Guidance. arXiv:2207.12598 (2022), preprint
48. Müller-Franzes G, Niehues JM, Khader F et al. Diffusion Probabilistic Models beat GANs on Medical Images. arXiv:2212.07501 (2022), preprint. Sci Rep 13, 12098 (2023)
49. Kazerouni A, Aghdam EK, Heidari M et al. Diffusion models in medical imaging: A comprehensive survey. Medical Image Analysis (2023). doi:10.1016/j.media.2023.102846
50. Akrout M, Gyepesi B, Holló P et al. Diffusion-based Data Augmentation for Skin Disease Classification: Impact Across Original Medical Datasets to Fully Synthetic Images. arXiv:2301.04802 (2023), preprint
51. Carlini N, Hayes J, Nasr M et al. Extracting Training Data from Diffusion Models. arXiv:2301.13188 (2023), preprint
52. Heusel M, Ramsauer H, Unterthiner T et al. GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. arXiv:1706.08500 (2017), preprint. Advances in Neural Information Processing Systems 30 (NIPS 2017)
53. Kynkäänniemi T, Karras T, Aittala M et al. The Role of ImageNet Classes in Fréchet Inception Distance. arXiv:2203.06026 (2022), preprint
54. Woodland M, Castelo A, Taie MA et al. Feature Extraction for Generative Medical Imaging Evaluation: New Evidence Against an Evolving Trend. arXiv:2311.13717 (2023), preprint. MICCAI 2024. Lecture Notes in Computer Science, vol 15012. Springer, Cham (2024)
55. Bińkowski M, Sutherland DJ, Arbel M et al. Demystifying MMD GANs. arXiv:1801.01401 (2018), preprint
56. Yang CHH, Huang JH, Liu F et al. A Novel Hybrid Machine Learning Model for Auto-Classification of Retinal Diseases. arXiv:1806.06423 (2018), preprint. ICML-IJCAI Workshop 2018
57. Yang CHH, Liu F, Huang JH et al. Auto-Classification of Retinal Diseases in the Limit of Sparse Data Using a Two-Streams Machine Learning Model. arXiv:1808.05754 (2018), preprint. Asian Conference on Computer Vision (ACCV), Artificial Intelligence for Retinal Image Analysis Workshop, December 2-6, 2018
58. Liu YC, Yang HH, Yang CHH et al. Synthesizing New Retinal Symptom Images by Multiple Generative Models. arXiv:1902.04147 (2019), preprint. AI for Retinal Image Analysis Workshop ACCV 2018
59. Huang JH, Yang CHH, Liu F et al. DeepOpht: Medical Report Generation for Retinal Images via Deep Models and Visual Explanation. arXiv:2011.00569 (2020), preprint
