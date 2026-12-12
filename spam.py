import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Training Dataset (Real-world SMS/Email messages)
# Label: 1 = Spam/Scam, 0 = Safe/Normal Message
data = {
    'message': [
        "Congratulations! You won a free iPhone 15. Click here to claim now!",
        "Urgent: Your bank account has been suspended. Verify your PIN immediately.",
        "Hey, are we still meeting at 5 PM for coffee today?",
        "Win Rs. 50,000 cash prize! Send your CNIC number to claim reward.",
        "Please find attached the project report for tomorrow's meeting.",
        "FREE entry into our weekly lottery! Text WIN to 8080 now.",
        "Can you send me the notes from today's Python lecture?",
        "Limited time offer! Get 90% discount on luxury watches, order now!",
        "Mom called, she asked you to buy groceries on your way home.",
        "Your parcel delivery failed. Pay Rs. 200 fee at this link to reschedule.",
        "Let's push the updated code to GitHub before the deadline.",
        "Exclusive deal just for you! Claim your free gift card today.",
        "Are you coming to university tomorrow morning?",
        "ALERT: Unauthorized login detected. Reset your password at fake-link.com",
        "Thanks for your help with the website layout, it looks great now!",
        "You have been selected for a guaranteed personal loan without documents."
    ],
    'label': [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# 2. Text ko numbers mein convert karna (TF-IDF Vectorization)
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
X = vectorizer.fit_transform(df['message'])
y = df['label']

# 3. Data ko Training (75%) aur Testing (25%) mein split karna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 4. Machine Learning Model Develop aur Train karna (Multinomial Naive Bayes)
model = MultinomialNB()
model.fit(X_train, y_train)

# 5. Model ko Test aur Evaluate karna
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print("   AI SPAM & PHISHING MESSAGE DETECTOR (NLP)")
print("=" * 50)
print(f"Model Accuracy on Test Set: {accuracy * 100:.2f}%\n")

# 6. Practical AI Solution: Live Message Scanner
def scan_message():
    while True:
        user_msg = input("Enter a message to scan (or type 'exit' to quit): ")
        if user_msg.lower() == 'exit':
            print("Exiting AI Scanner. Goodbye!")
            break
        if not user_msg.strip():
            continue

        # User ke text ko vector mein badal kar predict karna
        msg_vector = vectorizer.transform([user_msg])
        prediction = model.predict(msg_vector)[0]
        confidence = model.predict_proba(msg_vector)[0][prediction] * 100

        if prediction == 1:
            print(f"🚨 SPAM / SCAM DETECTED! (Confidence: {confidence:.1f}%)\n")
        else:
            print(f"✅ SAFE MESSAGE (Confidence: {confidence:.1f}%)\n")

if __name__ == "__main__":
    scan_message()