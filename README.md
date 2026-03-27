# News Topic Classifier using BERT

## Objective
The goal of this project is to build a Natural Language Processing model that classifies news headlines into topic categories.

## Dataset
AG News Dataset containing four classes:
- World
- Sports
- Business
- Sci/Tech

## Methodology
- Dataset loaded using Hugging Face Datasets
- Text preprocessing using BERT tokenizer
- Fine-tuned BERT Base Uncased model for classification
- Model evaluated using Accuracy and F1 Score

## Model
Pretrained transformer model:
BERT Base Uncased

## Results
Accuracy: ~93–94%
F1 Score: ~0.93

## Deployment
A Streamlit web app allows users to input a news headline and get the predicted category in real time.

## Technologies Used
Python  
Transformers  
PyTorch  
Streamlit  
Scikit-learn