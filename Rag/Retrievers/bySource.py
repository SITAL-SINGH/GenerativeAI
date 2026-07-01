from langchain_community.retrievers import ArxivRetriever


retriever = ArxivRetriever(
    load_max_docs=20,  # numbers of paper to retrieve
    load_all_available_meta=True
)

# query arxiv
docs = retriever.invoke("AI")

# print results
for i, doc in enumerate(docs):
    print("\nRESULT: ", i+1)
    print("Title", doc.metadata.get("Title"))
    print("Summary: ", doc.page_content)