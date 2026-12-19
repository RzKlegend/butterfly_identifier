# Butterfly Identifier & Chatbot

An intelligent Python application that uses Computer Vision to identify butterflies and a Natural Language interface to answer questions about them.

## Features
- **Instant Identification:** Uses a pre-trained MobileNetV2 model to recognize butterfly species from images.
- **Smart Chatbot:** Ask questions like *"What does it eat?"* or *"Where is it found?"* and get specific answers.
- **Live Data:** Fetches up-to-date biological data from Wikipedia dynamically.

## Stack
- **Python** (Logic & API)
- **TensorFlow/Keras** (Deep Learning Model)
- **Wikipedia-API** (Data Fetching)
- **NumPy** (Image processing)

## Installation
1. Clone the repo:
   ```bash
   git clone https://github.com/RzKlegend/butterfly_identifier.git
   cd butterfly_identifier
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Put a butterfly photo in the project folder as `butterfly.jpg`.
4. Run:
   ```bash
   python butterfly_brain.py
   ```

## Note
The model is a pre-trained MobileNetV2 (ImageNet), not custom-trained. It only recognizes the few butterfly classes ImageNet contains. The chatbot is keyword-based and answers from the species' Wikipedia page.
