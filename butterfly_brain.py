import os
import numpy as np
import tensorflow as tf
import wikipediaapi
import re
import sys

# --- CONFIGURATION ---
# Force standard text encoding to prevent emoji crashes on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# --- IMPORTS FOR AI ---
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image as keras_image

class ButterflyAI:
    def __init__(self):
        print("[INIT] Loading the AI Brain... (This takes a few seconds)")
        
        # 1. Setup Wikipedia (The Knowledge Base)
        self.wiki = wikipediaapi.Wikipedia(
            user_agent='ButterflyChat/1.0 (contact: akash@example.com)',
            language='en'
        )
        
        # 2. Setup Computer Vision (The Eyes)
        self.model = MobileNetV2(weights='imagenet')
        print("[SUCCESS] AI Ready. I can see and talk now.")

    def predict_and_chat(self, image_path):
        if not os.path.exists(image_path):
            print(f"[ERROR] Image not found: {image_path}")
            return

        # --- STEP 1: SEE THE IMAGE ---
        print("\n[👀] Looking at the image...")
        img = keras_image.load_img(image_path, target_size=(224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # Predict
        predictions = self.model.predict(img_array, verbose=0)
        decoded_preds = decode_predictions(predictions, top=1)[0]
        
        # Get result
        species_name = decoded_preds[0][1].replace('_', ' ')
        confidence = decoded_preds[0][2] * 100

        print("-" * 50)
        print(f"I am {confidence:.1f}% sure this is a: **{species_name.upper()}**")
        print("-" * 50)

        # --- STEP 2: START THE CHAT ---
        self.start_chat_session(species_name)

    def start_chat_session(self, species_name):
        print(f"\n[📖] Reading everything about {species_name}...")
        page = self.wiki.page(species_name)

        if not page.exists():
            print(f"[SORRY] I couldn't find detailed info on '{species_name}' in my library.")
            return

        print(f"\n✅ Ready! I know everything about the {species_name}.")
        print("You can ask me things like:")
        print(" - 'What does it eat?'")
        print(" - 'Where does it live?'")
        print(" - 'Is it poisonous?'")
        print("(Type 'quit' to stop)")
        print("-" * 50)

        # Get full text content
        full_text = page.text.lower()
        
        while True:
            user_input = input("\nExample User: ").lower().strip()
            
            if user_input in ['quit', 'exit', 'bye']:
                print("Goodbye!")
                break

            # --- SMART SEARCH LOGIC ---
            found_answer = False
            
            # 1. Check for specific sections based on keywords
            if any(word in user_input for word in ['eat', 'food', 'diet', 'prey']):
                found_answer = self.print_section(page, ['Diet', 'Food', 'Biology', 'Ecology'])
            
            elif any(word in user_input for word in ['live', 'where', 'habitat', 'found', 'location']):
                found_answer = self.print_section(page, ['Distribution', 'Habitat', 'Range'])
                
            elif any(word in user_input for word in ['look', 'color', 'appearance', 'wing']):
                found_answer = self.print_section(page, ['Description', 'Appearance'])
            
            # 2. If no section found, search the text for the specific keyword sentence
            if not found_answer:
                sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', page.text)
                relevant_sentences = []
                
                # Filter sentences that contain the user's main words
                search_words = [w for w in user_input.split() if len(w) > 3] # Ignore small words like 'is', 'the'
                
                if search_words:
                    for sentence in sentences:
                        if any(word in sentence.lower() for word in search_words):
                            relevant_sentences.append(sentence)
                            if len(relevant_sentences) >= 2: break # Limit to 2 sentences
                
                if relevant_sentences:
                    print(f"\n[AI]: Here is what I found: \"{' '.join(relevant_sentences)}\"")
                else:
                    print("\n[AI]: I couldn't find a specific answer in the text. Try asking differently!")

    def print_section(self, page, section_titles):
        """ Helper to find and print a specific section from Wikipedia """
        for title in section_titles:
            # Look for sections (case insensitive)
            for section in page.sections:
                if title.lower() in section.title.lower():
                    print(f"\n[AI ({section.title})]: {section.text[0:500]}...") # Print first 500 chars
                    return True
        return False

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    app = ButterflyAI()
    
    # Ensure filename matches your image
    image_name = "butterfly.jpg" 

    # Quick check for .jpeg vs .jpg confusion
    if not os.path.exists(image_name) and os.path.exists("butterfly.jpeg"):
        image_name = "butterfly.jpeg"

    app.predict_and_chat(image_name)