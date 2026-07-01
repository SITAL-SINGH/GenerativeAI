from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFacePipeline
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text_generation",
    model_kwargs={
        "trust_remote_code": True
    },
    pipeline_kwargs=dict(
        max_new_tokens=255,
        do_sample=False,
        repetition_penalty=1.07
    )
)
model = ChatHuggingFace(llm=llm)
response = model.invoke("Tell about the technology")
print(response.content)