import tkinter as tk
from tkinter import scrolledtext
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. NLP ENGINE & KNOWLEDGE BASE SETUP
# ==========================================

# Define a knowledge base: Questions mapping to specific Bot Responses
knowledge_base = {
    "hello hi greetings hey there": "Hello Student! How can I help you today?",
    "when are the exams date timetable assessment test schedule": "Exams start next month. Check the student portal for your specific timetable.",
    "how much is tuition fee structure payment practical administrative fees cost": "Please contact the admin office or check the finance tab online for fee details.",
    "Can you give me the admin cntact number or email id": "Admin Office Phone : 6578942053 and email id: admin1@gmail.com / admin2@gmail.com.",
    "where is the library timing books library card location": "The campus library is open from 8 AM to 8 PM on weekdays."
}

# Extract questions (keys) and responses (values)
questions = list(knowledge_base.keys())
responses = list(knowledge_base.values())

# Initialize and fit the TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
vectorizer.fit(questions)

def get_bot_response(user_input):
    user_input = user_input.strip().lower()
    if not user_input:
        return None
    
    if user_input == 'bye':
        return "Goodbye!"
        
    # Calculate vector space similarity
    user_vector = vectorizer.transform([user_input])
    question_vectors = vectorizer.transform(questions)
    
    similarity_scores = cosine_similarity(user_vector, question_vectors)[0]
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]
    
    # 20% match confidence threshold
    if highest_score > 0.2:
        return responses[best_match_idx]
    else:
        return "Sorry, I am not quite sure about that. Could you rephrase your question?"


# ==========================================
# 2. TKINTER GUI LAYOUT & LOGIC
# ==========================================

def send_message(event=None):
    user_text = user_entry.get().strip()
    if not user_text:
        return
    
    # Display User Message
    chat_log.config(state=tk.NORMAL)
    chat_log.insert(tk.END, f"You: {user_text}\n", "user_style")
    user_entry.delete(0, tk.END)
    
    # Process and Display Bot Response
    bot_reply = get_bot_response(user_text)
    if bot_reply:
        chat_log.insert(tk.END, f"Bot: {bot_reply}\n\n", "bot_style")
        
    chat_log.config(state=tk.DISABLED)
    chat_log.yview(tk.END) # Automatically scroll down to the newest message
    
    # Gracefully exit if the user typed 'bye'
    if user_text.lower() == 'bye':
        root.after(1500, root.destroy) 

# Main Window Initialization
root = tk.Tk()
root.title("Advanced Student Chatbot")
root.geometry("450x550")
root.configure(bg="#f0f2f5")

# Header Title Block
header = tk.Label(root, text="STUDENT ASSISTANT PORTAL", bg="#107c41", fg="white", font=("Arial", 12, "bold"), pady=12)
header.pack(fill=tk.X)

# Chat History Display Frame
chat_log = scrolledtext.ScrolledText(root, wrap=tk.WORD, state=tk.DISABLED, font=("Arial", 10), bg="white", bd=0)
chat_log.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

# Formatting Text Styles
chat_log.tag_config("user_style", foreground="#1a73e8", font=("Arial", 10, "bold"))
chat_log.tag_config("bot_style", foreground="#333333")

# Set System Initial Greeting
chat_log.config(state=tk.NORMAL)
chat_log.insert(tk.END, "Bot: Welcome! Ask me about exams, fees, or library timings. Type 'bye' to exit.\n\n", "bot_style")
chat_log.config(state=tk.DISABLED)

# Lower Deck Controls Frame
input_frame = tk.Frame(root, bg="#f0f2f5")
input_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

# Text Entry Widget
user_entry = tk.Entry(input_frame, font=("Arial", 11), bd=1, relief=tk.SOLID)
user_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 5))
user_entry.bind("<Return>", send_message) # Map Enter key to execution
user_entry.focus()

# Send Button Widget
send_button = tk.Button(input_frame, text="Send", font=("Arial", 10, "bold"), bg="#107c41", fg="white", activebackground="#0b592e", activeforeground="white", bd=0, width=8, command=send_message)
send_button.pack(side=tk.RIGHT, ipady=5)

root.mainloop()