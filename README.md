CNN-LSTM Image Caption Generator

Project Overview

The CNN-LSTM Image Caption Generator is a Deep Learning project that automatically generates meaningful captions for images.

It combines Convolutional Neural Networks (CNN) and Long Short-Term Memory (LSTM) networks to understand image features and generate natural language descriptions.

Technologies Used

- Python
- PyTorch
- Deep Learning
- CNN (Convolutional Neural Network)
- LSTM (Long Short-Term Memory)
- Streamlit
- NumPy
- Pillow
- TensorBoard

Project Architecture

CNN + LSTM

1. CNN extracts important visual features from the input image.
2. Word Embedding converts words into numerical vectors.
3. LSTM learns sequential information.
4. The model generates captions word by word.

Project Structure

Image-Caption-Generator/
│
├── train.py
├── model.py
├── dataset.py
├── app.py
├── evaluate.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── captions.txt
│
├── checkpoints_new/
│
└── sample_images/

Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Move into the project directory:

cd Image-Caption-Generator

Install the required libraries:

pip install -r requirements.txt

Model Training

Run the training script:

python train.py

The model is trained using CNN-LSTM architecture.

Default training configuration:

- Epochs: 20
- Batch Size: 16
- Learning Rate: 0.0001
- Embedding Size: 256
- Hidden Size: 512
- Image Size: 224 × 224

Run the Streamlit Application

Start the application:

streamlit run app.py

Upload an image through the Streamlit interface to generate its caption.

Model Evaluation

The model's performance can be evaluated using the evaluation script.

python evaluate.py

BLEU Score can be used to measure the similarity between generated captions and reference captions.

Applications

- Image understanding
- Automatic image description
- Assistive technology
- Image-based content generation
- Computer Vision and Natural Language Processing

Future Improvements

- Improve caption generation accuracy.
- Experiment with Transformer-based architectures.
- Improve image feature extraction.
- Evaluate performance using BLEU and other metrics.

Author

Rani Kumari

Conclusion

This project demonstrates how Deep Learning combines Computer Vision and Natural Language Processing to generate meaningful descriptions of images using CNN and LSTM.
