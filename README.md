# GTR: Graph-Transformer Learning for Retinal Vessel Segmentation

**Vision-Transformer with Graph Learning for Medical Segmentation**

DSA 4920 – Senior Project  
University of Central Missouri | Fall 2026

## Project Overview

This research explores retinal blood vessel segmentation using a hybrid deep learning framework that combines Convolutional Neural Networks (CNNs), Vision Transformers, and Graph Neural Networks (GNNs).

The objective is to improve vessel segmentation while preserving thin blood vessels, branching points, and vascular connectivity.

## Research Objectives

- Extract local vessel features using CNNs.
- Capture long-range spatial relationships using Transformers.
- Investigate vessel connectivity using Graph Neural Networks.
- Evaluate segmentation performance across retinal imaging datasets.
- Demonstrate retinal vessel segmentation through a web application.

## Proposed Methodology

### GTR Architecture Overview

The GTR framework investigates two complementary approaches to retinal vessel segmentation.

#### 1. Feature-Level Fusion (D-Fusion and S-Fusion)

```mermaid
flowchart TD
    A[Retinal Fundus Image] --> B[Green Channel and CLAHE]
    B --> C[CNN Encoder]
    C --> D[Transformer]
    C --> E[Feature Graph GNN]
    D --> F[Feature Fusion]
    E --> F
    F --> G[Decoder]
    G --> H[Vessel Segmentation Mask]
```

#### 2. Vessel-Graph Refinement (R-Graph)

```mermaid
flowchart TD
    A[Retinal Fundus Image] --> B[CNN-Transformer Model]
    B --> C[Initial Probability Map]
    C --> D[Thresholding and Skeletonization]
    D --> E[Vessel Graph Construction]
    E --> F[GNN Logit Corrections]
    C --> G[Prediction Refinement]
    F --> G
    G --> H[Refined Vessel Mask]
```

These diagrams represent the conceptual workflows of the two experimental configurations.

The project investigates two complementary approaches.

### 1. Feature-Level Fusion (D-Fusion and S-Fusion)

- CNN-based local feature extraction
- Transformer-based global feature learning
- Graph-based feature reasoning
- Feature fusion and segmentation decoding

### 2. Vessel-Graph Refinement (R-Graph)

- Initial CNN–Transformer segmentation
- Vessel skeletonization
- Graph construction from vessel structures
- GNN-based refinement of vessel predictions

## Datasets

| Dataset | Application |
|---|---|
| DRIVE | Retinal vessel segmentation |
| STARE | Retinal vessel segmentation |
| HRF | Combined dataset experiments |

## Experimental Results

| Model | Dataset | Dice | clDice |
|---|---|---:|---:|
| D-Fusion | DRIVE | 0.8143 | 0.8724 |
| S-Fusion | STARE | 0.8227 | 0.8775 |
| R-Graph | DRIVE | 0.7546 | 0.7714 |
| R-Graph | STARE | 0.8272 | 0.8696 |
| Combined Training | DRIVE, STARE, HRF | 0.8280 | — |

These experiments use different evaluation protocols, including validation, internal test subsets, and leave-one-out evaluation. Therefore, the results should not be interpreted as a direct performance ranking.

The STARE feature-fusion notebook also reports a Dice score of 0.8288. The difference between this value and the manuscript summary requires further verification.

### Qualitative Segmentation Results

#### DRIVE Dataset — Feature-Level Fusion

![DRIVE Segmentation](figures/drive/segmentation_example.png)

#### STARE Dataset — Feature-Level Fusion

![STARE Segmentation](figures/stare/segmentation_example.png)

#### Vessel-Graph Refinement

![Graph Refinement](figures/graph_refinement/example_1.png)

#### Challenging Segmentation Case

![Challenging Case](figures/graph_refinement/challenging_case.png)

### Training and Validation Performance

| DRIVE Training Loss | STARE Training Loss |
|---|---|
| ![DRIVE Loss](figures/drive/training_loss.png) | ![STARE Loss](figures/stare/training_loss.png) |

| DRIVE Validation Dice | STARE Validation Dice |
|---|---|
| ![DRIVE Dice](figures/drive/validation_dice.png) | ![STARE Dice](figures/stare/validation_dice.png) |

### Graph Feature Visualization

![GNN Features](figures/stare/gnn_features.png)


## RetinaSeg AI – Web Application

A Flask-based web application developed to demonstrate retinal vessel segmentation.

### Features

- Retinal image upload
- Blood vessel segmentation
- Binary vessel mask visualization
- Vessel overlay visualization
- Probability heatmaps
- Dice and SSIM evaluation with ground-truth masks
- Downloadable segmentation results

**Live Demo:**  
[Launch RetinaSeg AI](https://retinal-vessel-segmentation-transunet.onrender.com/)

The deployed TransUNet demonstration is evaluated separately from the proposed GTR experimental configurations.

## Technologies Used

- Python
- PyTorch
- NumPy
- OpenCV
- Scikit-image
- Matplotlib
- Vision Transformers
- Graph Neural Networks
- Flask
- Google Colab
- Jupyter Notebook
- Render

## Repository Structure

| Notebook | Description |
|---|---|
| [DRIVE_Feature_Fusion.ipynb](DRIVE_Feature_Fusion.ipynb) | CNN–Transformer–GNN feature fusion on DRIVE |
| [STARE_Feature_Fusion.ipynb](STARE_Feature_Fusion.ipynb) | CNN–Transformer–GNN feature fusion on STARE |
| [Vessel_Graph_Refinement.ipynb](Vessel_Graph_Refinement.ipynb) | Vessel-graph construction and GNN refinement |


## Getting Started

Clone the repository:

```bash
git clone https://github.com/PreethamMekala31/Retinal-Vessel-Segmentation.git
cd Retinal-Vessel-Segmentation
```

Open the corresponding notebook in Google Colab or Jupyter Notebook.

1. Enable a GPU runtime.
2. Install the dependencies specified in the notebook.
3. Obtain the required retinal imaging dataset.
4. Configure the dataset paths.
5. Execute preprocessing, training, and evaluation.
6. Save the trained model checkpoints for future inference.

Pretrained checkpoints are not currently included in this repository.

## Team Contributions

| Team Member | Contribution |
|---|---|
| Preetham Mekala | Hybrid CNN–Transformer–GNN feature fusion, model training, and evaluation |
| Nikhil Tummala | Vessel-graph construction, graph refinement, and experimental evaluation |
| Venkat Kiriti Sodadasi | Flask web application, model integration, visualization, and deployment |

## Limitations

- Thin vessels and small branching structures remain challenging.
- Graph refinement depends on the quality of initial segmentation.
- Different evaluation protocols limit direct model comparisons.
- Further independent validation is required.

## Future Work

- Improve thin-vessel detection and vascular connectivity.
- Evaluate models under consistent experimental protocols.
- Extend the framework to 3D OCTA imaging.
- Improve model efficiency and deployment.

## Authors

- Preetham Mekala
- Nikhil Tummala
- Venkat Kiriti Sodadasi

University of Central Missouri  
Warrensburg, Missouri, USA

## Disclaimer

This project is developed for academic and research purposes. It is not intended for clinical diagnosis.
