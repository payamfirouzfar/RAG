import os
from pypdf import PdfReader

keywords = [
    'disease','diseases','infection','infectious','diabetes','cancer','cardio','cardiovascular',
    'epidemic','pandemic','virus','bacteria','pathology','diagnosis','symptom','treatment',
]

for fname in sorted(os.listdir('.')):
    if not fname.lower().endswith('.pdf'):
        continue
    try:
        reader = PdfReader(fname)
        n = len(reader.pages)
        # collect text from first 3 pages for preview
        text = ''
        for i in range(min(3, n)):
            text += (reader.pages[i].extract_text() or '') + '\n'
        preview = ' '.join(text.split())[:1000]
        lower = preview.lower()
        matches = [k for k in keywords if k in lower]
    except Exception as e:
        n = 'error'
        preview = str(e)
        matches = []
    print(f"{fname}: {n} pages | matches: {matches}")
    print('preview:', preview[:400])
    print('-' * 60)
