import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# =============================================================================
# PHASE 1: Raw Human Language Understanding
# =============================================================================

def preprocess_text(text):
    """
    Perform deep text preprocessing using NLTK.
    - Normalize casing
    - Remove noise (URLs, punctuation, numbers)
    - Tokenize words
    - Remove stopwords
    - Lemmatize words to base meaning
    """
    # Normalize casing
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # Remove punctuation and numbers
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)

    # Tokenize words
    tokens = word_tokenize(text)

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Join back to string
    return ' '.join(tokens)

# Load dataset
df = pd.read_csv('sample_tickets.csv')
df['processed_text'] = df['text'].apply(preprocess_text)

print("Phase 1 completed: Dataset loaded and preprocessed.")
print(f"Sample processed text: {df['processed_text'].iloc[0]}")

# =============================================================================
# PHASE 2: Linguistic Signal Extraction
# =============================================================================

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df['processed_text'])
y = df['category']

print("Phase 2 completed: Text converted to TF-IDF vectors.")
print(f"TF-IDF shape: {X.shape}")

# =============================================================================
# PHASE 3: Ticket Intelligence Modeling
# =============================================================================

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
classifier = LogisticRegression(random_state=42, max_iter=1000)
classifier.fit(X_train, y_train)

# Predict on test set
y_pred = classifier.predict(X_test)
y_pred_proba = classifier.predict_proba(X_test)
confidence_scores = np.max(y_pred_proba, axis=1)

print("Phase 3 completed: Classifier trained and predictions made.")

# =============================================================================
# PHASE 4: Priority Reasoning Engine (RULE + ML HYBRID)
# =============================================================================

def assign_priority(text, predicted_category, confidence):
    """
    Assign priority based on keywords, category, and confidence.
    HIGH: business-critical, blocking, financial or system-down issues
    MEDIUM: functional issues with workaround
    LOW: informational or guidance-based tickets
    """
    text_lower = text.lower()
    
    # Critical keywords for HIGH priority
    critical_keywords = ['down', 'failure', 'critical', 'broken', 'crash', 'hacked', 'system down', 'cannot access', 'urgent']
    financial_keywords = ['refund', 'charge', 'overcharge', 'decline', 'double charge']
    
    # Medium keywords
    medium_keywords = ['slow', 'unresponsive', 'annoying', 'frustration', 'delay', 'late', 'incomplete', 'bug', 'error']
    
    has_critical = any(keyword in text_lower for keyword in critical_keywords)
    has_financial = any(keyword in text_lower for keyword in financial_keywords)
    has_medium = any(keyword in text_lower for keyword in medium_keywords)

    # Rules:
    # HIGH: Technical with critical issues, Billing with financial problems, or very low confidence
    if (predicted_category == 'technical' and has_critical) or (predicted_category == 'billing' and has_financial) or confidence < 0.3:
        priority = 'HIGH'
        reason = f"Category '{predicted_category}' with critical signals or low confidence ({confidence:.2f})"
    # MEDIUM: Functional issues or general inquiries with some urgency
    elif (predicted_category in ['technical', 'delivery', 'account'] and has_medium) or (predicted_category == 'general' and ('how' in text_lower or 'what' in text_lower)):
        priority = 'MEDIUM'
        reason = f"Category '{predicted_category}' with functional or informational issues"
    # LOW: Routine account changes or simple questions
    else:
        priority = 'LOW'
        reason = f"Category '{predicted_category}' is routine or low-impact"

    return priority, reason

# Apply to test set
priorities = []
reasons = []
for i, (text, cat, conf) in enumerate(zip(df.iloc[y_test.index]['text'], y_pred, confidence_scores)):
    pri, rea = assign_priority(text, cat, conf)
    priorities.append(pri)
    reasons.append(rea)

print("Phase 4 completed: Priorities assigned with reasoning.")

# =============================================================================
# PHASE 5: Decision Validation & Model Evaluation
# =============================================================================

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("Phase 5: Model Evaluation")
print(f"Accuracy: {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-Score: {f1:.2f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', xticklabels=classifier.classes_, yticklabels=classifier.classes_, 
            cbar_kws={'label': 'Number of Tickets'}, linewidths=0.5, linecolor='gray')
plt.title('Confusion Matrix - Model Performance', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Predicted Category', fontsize=12)
plt.ylabel('Actual Category', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

print("Confusion matrix saved as 'confusion_matrix.png'")

# Analyze misclassifications
misclassified = y_test != y_pred
misclassified_df = df.iloc[y_test.index][misclassified]
print("Common misclassifications:")
print(misclassified_df[['text', 'category']].head())

# =============================================================================
# PHASE 6: Operational Support Analytics
# =============================================================================

# For the entire dataset, predict categories and priorities
all_pred = classifier.predict(X)
all_proba = classifier.predict_proba(X)
all_conf = np.max(all_proba, axis=1)

all_priorities = []
for text, cat, conf in zip(df['text'], all_pred, all_conf):
    pri, _ = assign_priority(text, cat, conf)
    all_priorities.append(pri)

df['predicted_category'] = all_pred
df['priority'] = all_priorities
df['confidence'] = all_conf

# Analytics
category_counts = df['predicted_category'].value_counts()
priority_counts = df['priority'].value_counts()
high_priority_pct = (df['priority'] == 'HIGH').mean() * 100

print("Phase 6: Operational Support Analytics")
print("Ticket volume by category:")
print(category_counts)
print("\nUrgency distribution:")
print(priority_counts)
print(f"\nPercentage of high-risk tickets: {high_priority_pct:.2f}%")

# Identify bottlenecks: categories with high priority
high_priority_by_cat = df[df['priority'] == 'HIGH']['predicted_category'].value_counts()
print("\nHigh priority tickets by category:")
print(high_priority_by_cat)

# Additional Visualizations
# Bar chart for ticket volume by category
plt.figure(figsize=(12, 7))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
category_counts.plot(kind='bar', color=colors[:len(category_counts)], edgecolor='black', linewidth=0.5)
plt.title('Ticket Volume by Category', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Category', fontsize=12)
plt.ylabel('Number of Tickets', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('ticket_volume_by_category.png', dpi=300, bbox_inches='tight')
plt.close()

# Pie chart for priority distribution
plt.figure(figsize=(10, 8))
colors = ['#d62728', '#ff7f0e', '#2ca02c']  # Red for HIGH, Orange for MEDIUM, Green for LOW
explode = (0.1, 0, 0)  # explode HIGH slice
priority_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90, colors=colors, explode=explode, 
                     shadow=True, textprops={'fontsize': 12, 'fontweight': 'bold'})
plt.title('Priority Distribution of Support Tickets', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('')
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
plt.tight_layout()
plt.savefig('priority_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Bar chart for high-priority tickets by category
plt.figure(figsize=(12, 7))
colors = ['#d62728', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b']  # Different colors for each category
high_priority_by_cat.plot(kind='bar', color=colors[:len(high_priority_by_cat)], edgecolor='black', linewidth=0.5)
plt.title('High-Priority Tickets by Category', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Category', fontsize=12)
plt.ylabel('Number of High-Priority Tickets', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
# Add value labels on bars
for i, v in enumerate(high_priority_by_cat):
    plt.text(i, v + 0.1, str(v), ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('high_priority_by_category.png', dpi=300, bbox_inches='tight')
plt.close()

print("Additional visualizations saved: 'ticket_volume_by_category.png', 'priority_distribution.png', 'high_priority_by_category.png'")

# =============================================================================
# PHASE 7: Actionable Output Generation
# =============================================================================

output_df = df[['ticket_id', 'text', 'predicted_category', 'priority', 'confidence']]
output_df.columns = ['ticket_id', 'original_text', 'predicted_category', 'priority_level', 'confidence_score']
output_df.to_csv('ticket_intelligence_output.csv', index=False)

print("Phase 7 completed: Results saved to 'ticket_intelligence_output.csv'")

# =============================================================================
# PHASE 8: Business Impact Narrative
# =============================================================================

print("\n" + "="*60)
print("PHASE 8: Business Impact Narrative")
print("="*60)
print(f"""
This Customer Support Intelligence System transforms raw customer tickets into actionable insights, enabling support teams to prioritize and respond more effectively.

Key Business Impacts:
1. Reduced Response Time: By automatically classifying tickets and assigning priorities, support agents can focus on high-urgency issues first, potentially reducing average response time by 30-50%.

2. Improved SLA Compliance: The priority engine ensures critical issues (HIGH priority) are flagged immediately, helping meet strict SLAs for business-critical problems.

3. Enhanced Focus on Critical Issues: With analytics showing that {high_priority_pct:.1f}% of tickets are high-risk, managers can allocate resources accordingly, ensuring critical issues don't fall through the cracks.

4. Proactive Issue Resolution: Identifying recurring categories (e.g., technical issues) allows teams to develop preventive measures and knowledge base improvements.

5. Data-Driven Decision Making: The system provides quantitative insights into ticket patterns, enabling better staffing, training, and process improvements.

Overall, this AI-powered assistant acts as a force multiplier for customer support teams, turning unstructured complaints into structured, prioritized action items that drive faster resolution and higher customer satisfaction.
""")