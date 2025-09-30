import pandas as pd
import numpy as np
import string

# تحميل البيانات من ملف CSV
df =df = pd.read_csv("E:/dataminning/cos/train.csv")
 

# دالة لتنظيف النص: تحويل إلى أحرف صغيرة وحذف علامات الترقيم
def clean_text(text):
    if pd.isna(text):
        return ""
    return text.lower().translate(str.maketrans('', '', string.punctuation))

# تنظيف النصوص داخل العمود
documents = [clean_text(doc) for doc in df['description_x']]
filenames = [f"Row {i+1}" for i in range(len(documents))]

# إدخال استعلام المستخدم
query = clean_text(input("Enter your query: "))
query_words = query.split()

# تحويل النص إلى متجه بناءً على كلمات الاستعلام
def text_to_vector(text, words):
    vec = np.zeros(len(words))
    text_words = text.split()
    for i, word in enumerate(words):
        vec[i] = text_words.count(word)
    return vec

# تحويل الاستعلام والوثائق إلى متجهات
query_vector = np.ones(len(query_words))  # كل كلمة في الاستعلام تظهر مرة واحدة
doc_vectors = np.array([text_to_vector(doc, query_words) for doc in documents])

# دالة لحساب التشابه باستخدام Cosine Similarity
def cosine_similarity(u, v):
    return np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-10)

# حساب التشابه بين الاستعلام وكل وثيقة
similarities = np.array([cosine_similarity(query_vector, doc_vec) for doc_vec in doc_vectors])

# ترتيب النتائج حسب أعلى تشابه
sorted_indices = similarities.argsort()[::-1]

# عرض أعلى 5 نتائج بصيغة إنجليزية
print("\nTop matching rows:")
found = False
for idx in sorted_indices[:5]:
    if similarities[idx] > 0:
        print(f"{filenames[idx]} - similarity: {similarities[idx]:.3f}")
        print(f"Description: {df['description_x'][idx]}")
        print("-" * 50)
        found = True

# إذا لم يتم العثور على أي تطابق
if not found:
    print("No matching rows found.")
