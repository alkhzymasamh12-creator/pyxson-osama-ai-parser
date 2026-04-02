import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- 1. تشغيل المحرك الذكي ---
print("جاري تشغيل نظام المهندس أسامة... يرجى الانتظار")

# إعداد النموذج والقاعدة
model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embeddings = HuggingFaceEmbeddings(model_name=model)

# قراءة ملفك الـ PDF وتحويله لبيانات ذكية
loader = PyPDFLoader("text.pdf")
pages = loader.load_and_split()
vector_db = Chroma.from_documents(pages, embeddings)

# --- 2. واجهة البحث النهائية ---
print("\n" + "="*30)
print("نظام البحث الذكي جاهز!")
print("تطوير: المهندس أسامة")
print("="*30)

while True:
    query = input("\nاكتب سؤالك عن الملف (أو 'خروج'): ")
    if query.lower() in ['خروج', 'exit']: break
    
    # استخراج أفضل إجابة
    docs = vector_db.similarity_search(query, k=1)
    if docs:
        print(f"\nالإجابة من الملف:\n{docs[0].page_content}")