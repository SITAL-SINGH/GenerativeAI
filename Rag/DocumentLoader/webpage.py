from langchain_community.document_loaders import WebBaseLoader
 
url = "https://www.wuxiabox.com/novel/a-hundredfold-training-system-instantly-upgrades-999_1.html"

data = WebBaseLoader(url)
docs = data.load()

print(docs)