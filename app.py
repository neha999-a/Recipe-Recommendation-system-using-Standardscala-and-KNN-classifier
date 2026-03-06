import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import speech_recognition as sr
import re
import logging
import random
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Function definitions
def extract_data(dataframe, ingredient_filter, max_nutritional_values):
    try:
        columns = ['Calories', 'FatContent', 'SaturatedFatContent', 'CholesterolContent',
                   'SodiumContent', 'CarbohydrateContent', 'FiberContent', 'SugarContent', 'ProteinContent']
        filtered_data = dataframe.copy()
        for col, max_val in zip(columns, max_nutritional_values):
            filtered_data = filtered_data[filtered_data[col] <= max_val]
        if ingredient_filter:
            ingredient_filter = [ing.lower().strip() for ing in ingredient_filter if ing.strip()]
            if ingredient_filter:
                filtered_data = filtered_data[filtered_data['RecipeIngredientParts'].str.lower().apply(
                    lambda x: any(ing in x.replace('c(', '').replace(')', '').replace('"', '') for ing in ingredient_filter)
                )]
        selected_columns = ['RecipeId', 'Name', 'CookTime', 'PrepTime', 'TotalTime', 'RecipeIngredientParts'] + columns + ['RecipeInstructions']
        filtered_data = filtered_data[selected_columns]
        return filtered_data
    except Exception as e:
        logger.error(f"Error in extract_data: {e}")
        st.error(f"Error filtering data: {e}")
        return pd.DataFrame()

def scaling(dataframe):
    try:
        columns = ['Calories', 'FatContent', 'SaturatedFatContent', 'CholesterolContent',
                   'SodiumContent', 'CarbohydrateContent', 'FiberContent', 'SugarContent', 'ProteinContent']
        prep_data = dataframe[columns].to_numpy()
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(prep_data)
        return scaled_data, scaler
    except Exception as e:
        logger.error(f"Error in scaling: {e}")
        st.error(f"Error scaling data: {e}")
        return None, None

def nn_predictor(data):
    try:
        neigh = NearestNeighbors(n_neighbors=5)
        neigh.fit(data)
        return neigh
    except Exception as e:
        logger.error(f"Error in nn_predictor: {e}")
        st.error(f"Error creating NearestNeighbors model: {e}")
        return None

def build_pipeline(neigh, scaler, params):
    try:
        pipeline = {'neigh': neigh, 'scaler': scaler, 'params': params}
        return pipeline
    except Exception as e:
        logger.error(f"Error in build_pipeline: {e}")
        st.error(f"Error building pipeline: {e}")
        return None

def apply_pipeline(pipeline, input_data, extracted_data):
    try:
        scaled_input = pipeline['scaler'].transform(input_data)
        distances, indices = pipeline['neigh'].kneighbors(scaled_input)
        recommended_recipes = extracted_data.iloc[indices[0]].copy()
        if pipeline['params'].get('return_distance'):
            recommended_recipes['Distance'] = distances[0]
        return recommended_recipes
    except Exception as e:
        logger.error(f"Error in apply_pipeline: {e}")
        st.error(f"Error applying pipeline: {e}")
        return pd.DataFrame()

def recommend_by_calories(dataframe, max_daily_fat, max_nutritional_values, ingredient_filter=None, params={'return_distance': False}):
    try:
        extracted_data = extract_data(dataframe, ingredient_filter, max_nutritional_values)
        if extracted_data.empty:
            st.warning("No recipes match the given criteria. Try different ingredients or less strict nutritional constraints.")
            return pd.DataFrame()
        prep_data, scaler = scaling(extracted_data)
        if prep_data is None:
            return pd.DataFrame()
        neigh = nn_predictor(prep_data)
        if neigh is None:
            return pd.DataFrame()
        pipeline = build_pipeline(neigh, scaler, params)
        if pipeline is None:
            return pd.DataFrame()
        test_input = np.array([[0] * 9])
        test_input[0, 1] = max_daily_fat
        recommended_recipe = apply_pipeline(pipeline, test_input, extracted_data)
        return recommended_recipe
    except Exception as e:
        logger.error(f"Error in recommend_by_calories: {e}")
        st.error(f"Error generating recommendations: {e}")
        return pd.DataFrame()

def recognize_speech():
    try:
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            st.info("Listening... Please say your ingredients (e.g., 'chicken, garlic').")
            recognizer.adjust_for_ambient_noise(source)
            audio = recognizer.listen(source, timeout=5)
            st.info("Processing audio...")
            text = recognizer.recognize_google(audio)
            st.success(f"Speech recognized: '{text}'")
            return text
    except sr.WaitTimeoutError:
        st.error("No speech detected within the timeout period.")
        return ""
    except sr.UnknownValueError:
        st.error("Could not understand the audio. Please speak clearly.")
        return ""
    except Exception as e:
        logger.error(f"Error in speech recognition: {e}")
        st.error(f"Speech recognition error: {e}")
        return ""

def parse_voice_input(text):
    try:
        text = text.lower().strip()
        ingredients = []
        max_fat = 40.0
        max_nutritional_values = [600.0, 50.0, 15.0, 200.0, 80.0, 12.0, 25.0, 35.0, 50.0]

        words = re.split(r',|\band\b|\s+', text)
        stop_words = {'max', 'fat', 'content', 'calories', 'with', 'for', 'and', 'the', 'to', 'in', 'on'}
        ingredients = [word.strip() for word in words if word.strip() and len(word) > 2 and word not in stop_words]

        fat_pattern = r"(?:max fat|fat content)\s*:?\s*(\d+\.?\d*)"
        fat_match = re.search(fat_pattern, text, re.IGNORECASE)
        if fat_match:
            max_fat = float(fat_match.group(1))
            text = re.sub(fat_pattern, '', text)

        if not ingredients and text:
            ingredients = [text.strip()]

        logger.info(f"Raw speech: '{text}', Parsed ingredients: {ingredients}, Max fat: {max_fat}")
        return ingredients, max_fat, max_nutritional_values
    except Exception as e:
        logger.error(f"Error parsing voice input: {e}")
        st.error(f"Error parsing voice input: {e}")
        return [], 40.0, [600.0, 50.0, 15.0, 200.0, 80.0, 12.0, 25.0, 35.0, 50.0]

def ai_assistant(query, conversation_history=None):
    try:
        query = query.lower().strip()
        if not query:
            greetings = [
                "Hii! What's cooking today? Got any cravings?",
                "Hey there! Hungry for something tasty? What's up?",
                "Yo! Craving some food? Tell me what you're feeling!",
                "Hello! What's on your menu? Need a recipe idea?"
            ]
            return random.choice(greetings)

        if conversation_history is None:
            conversation_history = []

        conversation_history.append({"user": query})

        # Response templates for variety
        greeting_responses = [
            "Hii! I'm doing awesome, thanks for asking! What's on your mind? Craving something yummy?",
            "Hey! I'm great, ya! How about you? Hungry for a recipe?",
            "Yo, I'm good! How you holding up? Got a food craving?",
            "Hello! I'm here and ready to help. What's up? Feeling peckish?"
        ]
        craving_responses = [
            "Ooh, craving food? Let's whip up something tasty! Try ingredients like 'chicken, garlic' in the main panel. Any specific vibe?",
            "Hungry, huh? I feel ya! Pop some ingredients like 'tofu, broccoli' in the main panel. Want something quick or fancy?",
            "Food cravings hitting hard? Let's find something delish! Enter 'pasta, tomatoes' or whatever you're feeling in the main panel."
        ]
        recipe_responses = [
            "Yum, {ingredients}? Sounds like a plan! Enter those in the main panel for recipes. Want low-fat or spicy options?",
            "Ooh, {ingredients}? Love it! Pop those in the main panel to find tasty recipes. Quick or gourmet vibe?",
            "Nice pick with {ingredients}! Add them in the main panel for some awesome recipes. Any dietary goals?"
        ]
        nutrition_responses = [
            "Going for a {goal} diet? Set limits like max {value} in the main panel. Need healthy ingredient ideas?",
            "Healthy vibes with {goal}? Adjust sliders in the main panel for {value}. Want low-calorie tips?",
            "Love the {goal} focus! Use the main panel to tweak {value} limits. Shall I suggest nutritious ingredients?"
        ]
        how_are_you_responses = [
            "I'm doing great, ya! How about you? Craving something specific?",
            "All good here! What's your vibe today? Hungry for a recipe?",
            "I'm awesome, thanks! You good? Got any food cravings?"
        ]
        help_responses = [
            "Happy to assist! Try 'chicken, garlic' in the main panel or use the mic. What's your food mood?",
            "Here for ya! Enter ingredients or nutritional goals in the main panel. Craving something today?",
            "Let's cook something epic! Add ingredients or set fat limits in the main panel. What's up?"
        ]
        error_responses = [
            "Oops, something's funky! Try clear voice input or ingredients like 'tofu'. What's your craving?",
            "Hmm, trouble? Use simple ingredients like 'chicken' or check your mic. Want a recipe?",
            "Uh-oh, issue! Try 'garlic' or speak clearly. What's the food plan?"
        ]
        default_responses = [
            "Not sure what you mean, but I'm pumped to help! Try 'chicken recipes' or 'low-fat meals'. What's your craving?",
            "Hmm, let's retry! Say 'suggest tofu recipes' or 'healthy dishes'. What's cooking?",
            "Missed that one! Ask for 'pasta recipes' or 'low-calorie meals'. What's on your plate?"
        ]

        patterns = {
            "greeting|hi|hello|hey": {
                "condition": lambda q: any(word in q for word in ["hi", "hello", "hey", "hii"]),
                "response": lambda q: random.choice(greeting_responses)
            },
            "how are you|how you doing": {
                "condition": lambda q: any(phrase in q for phrase in ["how are you", "how you doing", "how's it going"]),
                "response": lambda q: random.choice(how_are_you_responses)
            },
            "craving|hungry|food": {
                "condition": lambda q: any(word in q for word in ["craving", "hungry", "food"]),
                "response": lambda q: random.choice(craving_responses)
            },
            "recipe|recommend|suggest": {
                "condition": lambda q: any(word in q for word in ["recipe", "recommend", "suggest", "dish", "meal"]),
                "response": lambda q: handle_recipe_query(q, conversation_history, recipe_responses)
            },
            "voice|speech|microphone": {
                "condition": lambda q: any(word in q for word in ["voice", "speech", "microphone", "mic"]),
                "response": lambda q: "Ya, voice input works perfectly! Hit the mic button and say 'chicken, garlic'. Keep it clear. Wanna try?"
            },
            "nutrition|calories|fat|diet": {
                "condition": lambda q: any(word in q for word in ["nutrition", "calories", "fat", "diet", "healthy"]),
                "response": lambda q: handle_nutrition_query(q, nutrition_responses)
            },
            "how|what|help": {
                "condition": lambda q: any(word in q for word in ["how", "what", "help", "use"]),
                "response": lambda q: random.choice(help_responses)
            },
            "error|issue|problem": {
                "condition": lambda q: any(word in q for word in ["error", "issue", "problem", "not working"]),
                "response": lambda q: random.choice(error_responses)
            }
        }

        for pattern_name, pattern in patterns.items():
            if pattern["condition"](query):
                response = pattern["response"](query)
                conversation_history.append({"assistant": response})
                return response

        response = random.choice(default_responses)
        conversation_history.append({"assistant": response})
        return response

    except Exception as e:
        logger.error(f"Error in AI assistant: {e}")
        response = "Oops, something went wrong! Try asking about recipes or ingredients. What's your craving?"
        conversation_history.append({"assistant": response})
        return response

def handle_recipe_query(query, conversation_history, responses):
    ingredients = []
    max_fat = None
    words = re.split(r',|\band\b|\s+', query)
    stop_words = {'recipe', 'suggest', 'recommend', 'dish', 'meal', 'with', 'for', 'and', 'the', 'to', 'in', 'on'}
    ingredients = [word.strip() for word in words if word.strip() and len(word) > 2 and word not in stop_words]

    fat_pattern = r"(?:max fat|fat content)\s*:?\s*(\d+\.?\d*)"
    fat_match = re.search(fat_pattern, query, re.IGNORECASE)
    if fat_match:
        max_fat = float(fat_match.group(1))

    if ingredients or max_fat is not None:
        ingredients_str = ", ".join(ingredients) if ingredients else "any ingredients"
        fat_str = f" with max fat {max_fat}g" if max_fat is not None else ""
        return random.choice(responses).format(ingredients=ingredients_str, fat=fat_str)
    else:
        for entry in reversed(conversation_history[:-1]):
            if entry.get("user") and any(word in entry["user"].lower() for word in ["recipe", "ingredient"]):
                return "Need some ingredients to suggest recipes! Try 'recipes with tofu' or 'low-fat dishes'. What's your craving?"
        return "What kind of recipe do you want? Say something like 'chicken recipes' or 'healthy meals'. What's cooking?"

def handle_nutrition_query(query, responses):
    if "low" in query or "healthy" in query:
        value = "calories" if "calories" in query else "fat"
        return random.choice(responses).format(goal="healthy", value=value)
    return random.choice(responses).format(goal="nutritional", value="fat")

if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []

def main():
    st.set_page_config(page_title="Diet Recommendation System", layout="wide")
    
    # Initialize session state
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    if 'input_key' not in st.session_state:
        st.session_state.input_key = 0

    st.title("🍕🍔🥗🍣🍩 Diet Recommendation System")
    st.markdown("Find recipes based on your preferred ingredients or nutritional constraints. Use text or voice input to specify your preferences.")
    
    # Applications Section
    st.markdown("**Why Use This App?**")
    st.markdown("""
    - **Personalized Meals**: Get recipes that match your ingredients and health goals, like low-fat or high-protein diets.
    - **Healthy Cooking**: Find meals for specific needs, like weight loss or heart health, with smart nutrition filters.
    - **Save Time**: Discover quick recipes using what you already have, perfect for busy days.
    - **Easy to Use**: Type or talk to find recipes fast, great for everyone, even if you're not tech-savvy.
    - **Reduce Waste**: Use ingredients you have to avoid throwing away food and save money.
    - **Diverse Diets**: Get recipes for vegetarian, vegan, gluten-free, or other diets.
    - **Learn Healthy Habits**: Discover nutritious recipes to make better food choices.
    """)

    with st.sidebar:
        st.header("AI Assistant")
        with st.form(key="ai_form", clear_on_submit=True):
            user_query = st.text_input("Ask the AI for help:", key=f"ai_input_{st.session_state.input_key}", placeholder="Type here, e.g., 'suggest chicken recipes'")
            submit = st.form_submit_button("Send")
            if submit and user_query:
                response = ai_assistant(user_query, st.session_state.conversation_history)
                st.session_state.input_key += 1
                st.write(f"**Assistant**: {response}")
        
        if st.session_state.conversation_history:
            st.markdown("**Recent Chats**")
            for entry in st.session_state.conversation_history[-4:]:
                if entry.get("user"):
                    st.write(f"**You**: {entry['user']}")
                if entry.get("assistant"):
                    st.write(f"**Assistant**: {entry['assistant']}")
        st.markdown("---")
        st.write("Use the main panel to input ingredients or nutritional preferences via text or voice. Ya, text/voice inputs work perfectly!")

    # Load dataset
    if 'dataset' not in st.session_state:
        try:
            st.session_state.dataset = pd.read_csv('recipes.csv')
        except FileNotFoundError:
            st.error("Dataset file 'dataset.csv' not found. Please ensure it is in the working directory.")
            return
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
            return

    # Load models
    if 'pipeline' not in st.session_state:
        try:
            st.session_state.pipeline = joblib.load('pipeline.pkl')
            st.session_state.scaler = joblib.load('scaler.pkl')
            st.session_state.neigh = joblib.load('nearest_neighbors_model.pkl')
        except FileNotFoundError:
            st.error("Model files not found. Please ensure 'pipeline.pkl', 'scaler.pkl', and 'nearest_neighbors_model.pkl' are in the working directory.")
            return
        except Exception as e:
            st.error(f"Error loading models: {e}")
            return

    st.header("Input Your Preferences")
    input_method = st.radio("Choose input method:", ("Text", "Voice"))

    ingredient_filter = None
    max_fat = 40.0
    max_nutritional_values = [600.0, 50.0, 15.0, 200.0, 80.0, 12.0, 25.0, 35.0, 50.0]

    if input_method == "Text":
        ingredients_input = st.text_input("Enter ingredients (comma-separated, e.g., chicken, garlic):")
        max_fat = st.number_input("Maximum Fat Content (g):", min_value=0.0, value=40.0, step=1.0)
        st.markdown("**Nutritional Constraints** (leave as default or adjust)")
        col1, col2, col3 = st.columns(3)
        with col1:
            max_calories = st.number_input("Max Calories:", min_value=0.0, value=600.0)
            max_sat_fat = st.number_input("Max Saturated Fat (g):", min_value=0.0, value=15.0)
            max_cholesterol = st.number_input("Max Cholesterol (mg):", min_value=0.0, value=200.0)
        with col2:
            max_sodium = st.number_input("Max Sodium (mg):", min_value=0.0, value=80.0)
            max_carbs = st.number_input("Max Carbohydrates (g):", min_value=0.0, value=12.0)
            max_fiber = st.number_input("Max Fiber (g):", min_value=0.0, value=25.0)
        with col3:
            max_sugar = st.number_input("Max Sugar (g):", min_value=0.0, value=35.0)
            max_protein = st.number_input("Max Protein (g):", min_value=0.0, value=50.0)

        ingredient_filter = [ing.strip() for ing in ingredients_input.split(',')] if ingredients_input else None
        max_nutritional_values = [
            max_calories, max_fat, max_sat_fat, max_cholesterol, max_sodium,
            max_carbs, max_fiber, max_sugar, max_protein
        ]
    else:
        if 'voice_processed' not in st.session_state:
            st.session_state.voice_processed = False
            st.session_state.ingredient_filter = None
            st.session_state.max_fat = 40.0
            st.session_state.max_nutritional_values = [600.0, 50.0, 15.0, 200.0, 80.0, 12.0, 25.0, 35.0, 50.0]

        if st.button("🎤 Record Voice Input"):
            voice_text = recognize_speech()
            if voice_text:
                ingredient_filter, max_fat, max_nutritional_values = parse_voice_input(voice_text)
                if not ingredient_filter:
                    st.warning("No valid ingredients recognized. Please try saying the ingredients clearly, e.g., 'chicken'.")
                else:
                    st.session_state.voice_processed = True
                    st.session_state.ingredient_filter = ingredient_filter
                    st.session_state.max_fat = max_fat
                    st.session_state.max_nutritional_values = max_nutritional_values
                    st.write(f"**Recognized Text**: {voice_text}")
                    st.write(f"**Parsed Ingredients**: {ingredient_filter}")
                    st.write(f"**Max Fat Content**: {max_fat}g")
                    st.write(f"**Nutritional Constraints**: {max_nutritional_values}")
            else:
                st.session_state.voice_processed = False
                st.warning("No valid input recognized. Please try again.")

        if st.session_state.voice_processed:
            ingredient_filter = st.session_state.ingredient_filter
            max_fat = st.session_state.max_fat
            max_nutritional_values = st.session_state.max_nutritional_values

    if st.button("Get Recommendations"):
        if input_method == "Voice" and not st.session_state.get('voice_processed', False):
            st.warning("Please record voice input first before getting recommendations.")
            return
        if input_method == "Text" and not ingredient_filter and max_fat == 0:
            st.warning("Please provide at least one ingredient or a maximum fat content.")
            return
        if not ingredient_filter:
            st.warning("No ingredients provided. Recommendations will be based on nutritional constraints only.")

        with st.spinner("Generating recommendations..."):
            recommended_recipes = recommend_by_calories(
                dataframe=st.session_state.dataset,
                max_daily_fat=max_fat,
                max_nutritional_values=max_nutritional_values,
                ingredient_filter=ingredient_filter,
                params={'return_distance': False}
            )

        if not recommended_recipes.empty:
            st.header("Recommended Recipes")
            recommended_recipes = recommended_recipes.drop(columns=["RecipeId", "CookTime", "PrepTime", "TotalTime"], errors='ignore')
            for idx, row in recommended_recipes.iterrows():
                with st.expander(f"{row['Name']}"):
                    st.write(f"**Ingredients**: {row['RecipeIngredientParts']}")
                    st.write(f"**Calories**: {row['Calories']:.1f}")
                    st.write(f"**Fat Content**: {row['FatContent']:.1f}g")
                    st.write(f"**Saturated Fat**: {row['SaturatedFatContent']:.1f}g")
                    st.write(f"**Cholesterol**: {row['CholesterolContent']:.1f}mg")
                    st.write(f"**Sodium**: {row['SodiumContent']:.1f}mg")
                    st.write(f"**Carbohydrates**: {row['CarbohydrateContent']:.1f}g")
                    st.write(f"**Fiber**: {row['FiberContent']:.1f}g")
                    st.write(f"**Sugar**: {row['SugarContent']:.1f}g")
                    st.write(f"**Protein**: {row['ProteinContent']:.1f}g")
                    st.write("**Instructions**:")
                    instructions = row['RecipeInstructions']
                    if isinstance(instructions, str) and instructions.startswith('c('):
                        try:
                            instructions = eval(instructions.replace('c(', '[').replace(')', ']'))
                            for step in instructions:
                                st.write(f"- {step}")
                        except:
                            st.write(instructions)
                    else:
                        st.write(instructions)
        else:
            st.warning("No recipes found matching your criteria. Try different ingredients (e.g., 'chicken') or adjust nutritional constraints.")

if __name__ == "__main__":
    main()