from pypdf import PdfReader

reader = PdfReader("progit.pdf")
print("Total pages:", len(reader.pages))

for number, page in enumerate(reader.pages, start=1):
    if 20 <= number <= 25:
        text = page.extract_text()
        print("--- Page", number, "---")
        print(text[:200])
