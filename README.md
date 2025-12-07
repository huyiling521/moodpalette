# 🎨 MoodPalette: Semantic Color Generation with CVAE & CLIP

## CS6180 Project by Yiling Hu, Derek Zhang


**MoodPalette** is an AI-powered design tool that bridges the gap between **abstract semantic language** and **visual color aesthetics**. Unlike traditional palette generators based on rigid color theory formulas, MoodPalette uses a deep generative model to understand "vibes" (e.g., *"Cyberpunk neon city"*, *"Pastel wedding"*) and generates cohesive 5-color palettes.

It features a novel **"Ultimate Inpainting"** architecture, allowing users to fix 0 to 4 specific colors as anchors, while the AI completes the rest of the palette based on the textual description.

---

## ✨ Key Features

* **🧠 Semantic Understanding**: Powered by OpenAI's **CLIP**, the model understands complex textual descriptions beyond simple color names (e.g., emotions, scenes, artistic styles).
* **🎨 Ultimate Inpainting (0-4 Anchors)**: A flexible generation mode. You can fix specific hex codes (Hard Constraints), and the AI will hallucinate the remaining colors to match both your constraints and the text description.
* **📚 Rich Semantic Dataset**: Trained on thousands of high-quality palettes, enriched with **XKCD** and **Author-defined** naming conventions to capture the nuances of human color perception.
* **🎛️ Interactive UI**: Built with Streamlit, offering bi-directional sync between hex inputs and color pickers, and real-time generation.

---

## 🛠️ Architecture & Philosophy

### The Core Problem
Traditional color tools force designers to choose between "Math" (algorithms) or "Search" (browsing databases). MoodPalette solves this by treating color generation as a **Conditional Generation** problem.

### The Model: CVAE + Frozen CLIP
The core architecture is a **Conditional Variational Autoencoder (CVAE)**.

1.  **Text Encoder (CLIP)**: Extracts a 512-dimensional semantic vector from the user's text prompt.
2.  **Conditioning (Masked Inputs)**: The model accepts a 15-dimensional color vector. During inference, user-selected colors are placed in their respective slots, while missing slots are masked with `-1`.
3.  **Generative Process**: The Decoder receives the Latent Vector ($z$), Text Embedding, and Partial Color Conditions to reconstruct the full 5-color palette.

### Training Strategy: Random Masking
To enable the "Inpainting" capability, we employ a dynamic training strategy:
* During training, we randomly mask **0 to 4 colors** from the ground truth palette.
* The model learns to reconstruct the full palette given *any* combination of partial hints and text descriptions.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.8+
* Anaconda or Miniconda (Recommended)

### Installation

1.  **Clone the repository**
    ```bash
    cd MoodPalette
    ```

2.  **Create a Conda Environment**
    ```bash
    conda create -n moodpalette python=3.10
    conda activate moodpalette
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

### 📥 Model Setup (Important!)

Before running the app, you need the pre-trained model weights.

1.  **Download the Model**:
    * [Download `mood_palette.pth` here](https://drive.google.com/file/d/18eMTWmV_JkLOFqUiw-7AhbGGAAYGYebF/view?usp=drive_link) 
    * *(Note: If you trained the model yourself, the file is already generated in the train folder.)*

2.  **Place the Model**:
    Move the downloaded file into the `train` directory. Your folder structure must look like this:

    ```text
    MoodPalette/
    ├── app.py
    ├── data/
    └── train/
        ├── train.py
        └── mood_palette.pth  <-- PLACE MODEL HERE
    ```

---

## 🖥️ Usage (Running the App)

Once the model is in place, start the interactive web interface:

```bash
streamlit run app.py