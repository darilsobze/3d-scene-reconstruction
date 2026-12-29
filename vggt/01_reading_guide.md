# VGGT: Summary and Reading Guide

**Paper:** *VGGT: Visual Geometry Grounded Transformer*, by J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht and D. Novotny
(University of Oxford VGG and Meta AI). arXiv 2503.11651, CVPR 2025 (Best Paper). Code: https://github.com/facebookresearch/vggt

All numbers below are taken from the PDF in this repo (`vggt.pdf`).

---

## 1. Summary (English)

**Problem.** Given a set of images of a static scene, recover its 3D structure: camera poses and intrinsics,
depth, a dense point cloud and point correspondences. The classic pipeline is SfM followed by MVS
(COLMAP: matching → triangulation → bundle adjustment). It is accurate but slow and fragile. DUSt3R and MASt3R
replaced part of it with a network, but they process **only two images at a time** and need an expensive
global alignment step afterwards.

**Idea.** Use one large transformer (~1.2B parameters) with almost no 3D-specific design, trained on many
3D-annotated datasets, that predicts **every 3D quantity for every image in one forward pass**:

```
f( I_1 … I_N )  →  for each frame i:  camera g_i (9-D) · depth D_i · point map P_i · tracking features T_i
```
- Camera `g = [quaternion q (4), translation t (3), field of view f (2)]`. The principal point is assumed to be at the image center.
- Everything is expressed in the **coordinate frame of the first camera**, which serves as the world frame.

**Architecture.**
1. **DINOv2** splits each image into 14×14 patches and turns them into tokens.
2. For each frame, add **1 camera token and 4 register tokens**. Frame 1 gets *different* learnable tokens,
   which is how the network knows which frame is the reference.
3. **Alternating-Attention (AA):** 24 blocks. Each block has one *frame-wise* self-attention (tokens attend only within
   their own image) and one *global* self-attention (tokens attend across all images). There is no cross-attention.
   Width 1024, 16 heads, QKNorm, LayerScale.
4. **Heads:**
   - the **camera head** (4 self-attention layers plus a linear layer) reads the camera tokens;
   - a **DPT head** reads image tokens from blocks 4, 11, 17 and 23 and outputs depth, the point map, their **uncertainty /
     confidence maps**, and tracking features;
   - a **CoTracker2-style tracker** uses those features to follow query points across all frames.

**Training.**
- Loss: `L = L_camera (Huber) + L_depth + L_pmap + 0.05·L_track`.
- The depth and point-map losses are **weighted by the predicted uncertainty** (aleatoric loss with a `−α log Σ` term)
  and include a **gradient term** that keeps edges sharp.
- **Normalization:** the ground truth is expressed in camera 1's frame and scaled by the average distance of the 3D points
  to the origin. Predictions are *not* normalized: the network learns to output this canonical scale.
  **As a result, VGGT outputs are not in meters** (this is the gap for Project 1b).
- 160K iterations, AdamW, peak learning rate 2e-4 with cosine schedule, 2–24 frames per scene, 48 frames per batch,
  longest side 518 px, **64 A100s for 9 days**, bf16.
- 17 training datasets: CO3Dv2, ScanNet, MegaDepth, DL3DV, Hypersim, Aria, Replica, and others.
  **ARKitScenes is not among them**, so it is a fair held-out test set for us.

**Results** (feed-forward only, about 0.2 s on an H100):

| Task | Benchmark | VGGT | Best prior | Notes |
|------|-----------|------|-----------|-------|
| Camera pose | RealEstate10K, AUC@30 | **85.3** (93.5 with BA) | 78.9 (VGGSfM v2, ~10 s) | Re10K never seen in training |
| Camera pose | CO3Dv2, AUC@30 | **88.2** (91.8 with BA) | 83.4 | Table 1 |
| Multi-view depth | DTU, Overall ↓ | **0.382** without GT cameras | DUSt3R 1.741 | close to methods that *use* GT cameras |
| Point map | ETH3D, Overall ↓ | 0.709 (point head) / **0.677 (depth + camera)** | MASt3R 0.826 | Table 3 |
| Matching | ScanNet-1500, AUC@5 | **33.9** | RoMa 31.8 | not trained for two-view matching |

**Main lessons.**
- Alternating attention clearly beats global-only attention and cross-attention (ETH3D 0.709 vs. 0.827 vs. 1.061).
- Training on several tasks together helps, especially the camera loss.
- **Point clouds built from the depth and camera heads are more accurate than the point-map head's own output.**
- Adding bundle adjustment on top still improves results, so feed-forward prediction alone is not yet optimal.

**Limitations** (stated by the authors and confirmed by later work):
- no fisheye or panoramic images;
- performance drops under extreme rotations;
- fails on large non-rigid motion;
- **memory grows quickly with the number of frames** (Table 9, H100: 100 frames take 21 GB and 3.1 s;
  200 frames take 40.6 GB and 8.8 s);
- **no metric scale** (a consequence of the normalization);
- cannot use extra sensor input such as depth, poses or intrinsics.

---

## 2. Résumé (Français)

**Problème.** À partir d'un ensemble d'images d'une scène statique, retrouver sa structure 3D : poses et paramètres
intrinsèques des caméras, cartes de profondeur, nuage de points dense et correspondances entre points. La chaîne classique
SfM puis MVS (COLMAP : appariement → triangulation → ajustement de faisceaux) est précise mais lente et fragile.
DUSt3R et MASt3R ont remplacé une partie de cette chaîne par un réseau, mais ils ne traitent **que deux images à la fois**
et ont besoin ensuite d'une coûteuse étape d'alignement global.

**Idée.** Un seul grand transformer (~1,2 milliard de paramètres), presque sans conception spécifique à la 3D,
entraîné sur un grand nombre de jeux de données annotés en 3D. En **une seule passe avant**, il prédit pour chaque image
la caméra (quaternion, translation, champ de vision), la profondeur, la carte de points et des descripteurs de suivi.
Tout est exprimé dans le **repère de la première caméra**.

**Architecture.**
1. **DINOv2** découpe chaque image en patchs et les transforme en tokens.
2. On ajoute à chaque image un **token caméra et 4 tokens « registre »**. La première image reçoit des tokens distincts,
   ce qui permet au réseau de reconnaître l'image de référence.
3. **Attention alternée :** 24 blocs, chacun composé d'une auto-attention *intra-image* et d'une auto-attention
   *globale* (sur toutes les images).
4. **Têtes de prédiction :**
   - une **tête caméra** lit les tokens caméra ;
   - une **tête DPT** produit la profondeur, la carte de points, leurs **cartes de confiance** et les descripteurs de suivi ;
   - un module de type **CoTracker2** suit les points d'une image à l'autre.

**Entraînement.**
- Perte multi-tâches : caméra (Huber), plus profondeur et carte de points **pondérées par l'incertitude prédite**
  (avec un terme sur les gradients), plus suivi de points (poids 0,05).
- La vérité terrain est **normalisée** : repère de la caméra 1, et échelle fixée par la distance moyenne des points à
  l'origine. **Les sorties ne sont donc pas en mètres.** C'est précisément le manque que vise le projet 1b.
- 64 A100 pendant 9 jours, 17 jeux de données. **ARKitScenes n'en fait pas partie**, ce qui en fait un bon jeu de test
  indépendant.

**Résultats.**
- Avec seulement ~0,2 s par scène, VGGT dépasse les méthodes à optimisation :
  - poses : AUC@30 de 85,3 sur RealEstate10K et de 88,2 sur CO3Dv2 ;
  - DTU : 0,382 sans caméras connues ;
  - ETH3D : 0,677.
- Avec un ajustement de faisceaux en plus, les résultats s'améliorent encore.
- Les points reconstruits à partir de **profondeur + caméra** sont plus précis que ceux de la tête « carte de points ».

**Limites.**
- Pas d'images fisheye ni panoramiques.
- Rotations extrêmes difficiles, et grandes déformations non rigides non gérées.
- **La mémoire augmente fortement avec le nombre d'images** (40,6 Go pour 200 images).
- **Pas d'échelle métrique.**
- Impossible d'utiliser des capteurs supplémentaires (LiDAR, poses ARKit).

---

## 3. How to read this paper (3 passes plus the code)

### Pass 0: Prerequisites (1–2 days, only what you are missing)
Check each item. If you cannot explain it in two sentences, study it first.

| Concept | Why it matters in VGGT | Good resource |
|---------|------------------------|---------------|
| Pinhole camera, intrinsics K, extrinsics [R\|t], projection | the camera head's output `g` | Hartley & Zisserman ch. 6; Szeliski ch. 2 |
| Quaternions, field of view ↔ focal length | how `g` is parametrized | any "rotation representations" tutorial |
| Depth map → 3D point (unprojection) | "depth + camera beats the point head" | write it yourself in NumPy |
| Epipolar geometry, essential matrix, PnP, triangulation | the classic pipeline that VGGT replaces | H&Z ch. 9–10; COLMAP paper |
| Bundle adjustment | the "+ BA" rows of the tables | Triggs et al., "Bundle Adjustment – A Modern Synthesis" |
| ViT, self-attention, DINOv2, register tokens | the backbone | ViT, DINOv2 and "ViTs Need Registers" papers |
| DPT head | the dense predictions | DPT paper (Ranftl et al. 2021) |
| **DUSt3R point maps** | VGGT's direct ancestor | **read the DUSt3R paper (sections 1–3) before VGGT** |
| Aleatoric-uncertainty loss | the confidence maps | Kendall & Gal 2017 |
| Metrics: AUC@30 (RRA/RTA), Accuracy / Completeness / Chamfer, Umeyama alignment | needed to reproduce the tables | the paper's sections 4.1–4.3 |

### Pass 1: The big picture (30 min)
Read: title, abstract, Fig. 1, the intro's last paragraph (contributions), Fig. 2, the headers of Tables 1–3 and section 5 (limitations).
**Goal:** answer in 5 lines: *What is the input? What is the output? Why is it new? Does it work? What does it not do?*

### Pass 2: The method (2–3 h, pen and paper)
Read section 3 (Method) slowly and **draw the architecture yourself**:
- Write out the tensor shapes: `B×N×3×H×W` → patches (`H/14 × W/14`) → tokens `N×(K+5)×1024` → heads.
- Explain to yourself why frame 1 gets special tokens, and why the model is permutation-equivariant for frames 2…N.
- Write the loss (equation 2 and the depth loss) and explain each term, especially what happens to `Σ` when a pixel is hard.
- Understand the **normalization paragraph**. It explains why there is no metric scale.

### Pass 3: Experiments and critique (2 h)
For each table, write down: dataset, number of frames, metric, how predictions are **aligned** to ground truth
(Umeyama or scale alignment), and the hardware. **You will need exactly this to reproduce the tables.**
Then read the ablations (Tables 5–6), Table 9 (runtime and memory) and Appendix B (implementation details).
**Critique:** list three weaknesses yourself before re-reading the limitations, then compare.

### Pass 4: The code (half a day)
Clone the repo and follow one forward pass. Key files (names may differ slightly):
- `vggt/models/vggt.py`: the top-level model;
- `vggt/models/aggregator.py`: DINO patch embedding, camera and register tokens, the alternating-attention loop;
- `vggt/heads/camera_head.py` and `vggt/heads/dpt_head.py`: the prediction heads;
- `vggt/utils/pose_enc.py`: converts the 9-D encoding into extrinsics and intrinsics;
- `vggt/utils/geometry.py`: unprojects depth into a point map.

Map **every paper equation to a line of code**. Write the mapping in `docs/vggt/02_code_map.md`.

### Pass 5: Check your understanding (self-test, interview style)
1. Why does VGGT output a field of view instead of a focal length, and what does the principal-point assumption cost?
2. Why do depth + camera give better 3D points than the point-map head, even though both are trained?
3. What does global attention cost in compute and memory, as a function of N frames and K tokens? Relate this to Table 9.
4. Why is VGGT not metric? Propose two ways to make it metric with an iPhone (→ Project 1b).
5. How would you turn VGGT into a streaming model for ARKit? What breaks? (Hint: global attention is bidirectional.)
6. Why does BA still help after a feed-forward prediction? What would you use instead on a device?
7. Why is DINOv2 used for patchify instead of a plain convolution? (See section 5.)

---

## 4. What to reproduce on Colab (next step)

Choose these targets because they are small and match how the model would be used on a device:

| Target | Why | Cost on Colab |
|--------|-----|---------------|
| **Table 9**: runtime and memory vs. number of frames | easy, and the starting point of the efficiency / streaming gap | L4 or A100, about 1 h |
| **Table 3**: ETH3D point maps (10 frames per scene, Umeyama alignment) | small dataset; tests "point head vs. depth + camera" | A100, a few hours |
| **Table 1, Re10K or CO3Dv2 subset**: AUC@30 with 10 frames | camera pose, the core of ARKit tracking | subset only; full CO3Dv2 is very large |
| **ARKitScenes** (not in the paper) | held-out, iPhone LiDAR ground truth; the baseline for Project 1b | A100, 20 validation scenes |

Expect your numbers to differ slightly from the paper's: the paper used H100 + FlashAttention-3, and Colab GPUs
are different hardware. Record the GPU, precision (bf16 or fp16), image resolution and frame sampling seed for every run.
