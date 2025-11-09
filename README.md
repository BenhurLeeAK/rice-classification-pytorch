\# 🌾 Rice Classification using PyTorch



A deep learning project that classifies rice varieties based on morphological features using a fully connected neural network built with \*\*PyTorch\*\*.



---



\## 🚀 Project Overview

This project demonstrates the full deep learning workflow on a tabular dataset using PyTorch, covering:

\- Data preprocessing and normalization

\- Custom dataset and dataloader creation

\- Model definition (MLP)

\- Training, validation, and testing loops

\- Visualization of accuracy and loss



---



\## 📊 Dataset

The dataset (`riceClassification.csv`) contains morphological features of rice grains such as:



| Feature | Description |

|----------|--------------|

| Area | Area of the rice grain |

| MajorAxisLength | Length of major axis |

| MinorAxisLength | Length of minor axis |

| Eccentricity | Shape elongation |

| ConvexArea | Area of convex hull |

| EquivDiameter | Equivalent diameter |

| Extent | Ratio of contour area to bounding box area |

| Perimeter | Perimeter of grain |

| Roundness | Circularity metric |

| AspectRatio | Width-to-height ratio |

| Class | Target label (0 or 1) |



---



\## 🧩 Model Architecture

A simple \*\*Multilayer Perceptron (MLP)\*\* with:

\- Input layer: `n\_features`

\- Hidden layer: 10 neurons (ReLU activation)

\- Output layer: 1 neuron (Sigmoid activation)



\*\*Loss Function:\*\* Binary Cross Entropy  

\*\*Optimizer:\*\* Adam  

\*\*Evaluation Metric:\*\* Accuracy  



---



\## 🧠 Results

After training for 10 epochs:



| Metric | Value |

|--------|--------|

| Training Accuracy | ~95% |

| Validation Accuracy | ~93% |

| Test Accuracy | ~92% |



Training and validation curves are saved under `plots/`.



---



\## 🧰 Tech Stack

\- Python

\- PyTorch

\- Pandas, NumPy

\- Scikit-learn

\- Matplotlib



---



\## 🧑‍💻 How to Run

1\. Clone the repo:

&nbsp;  ```bash

&nbsp;  git clone https://github.com/<your-username>/rice-classification-pytorch.git

&nbsp;  cd rice-classification-pytorch



