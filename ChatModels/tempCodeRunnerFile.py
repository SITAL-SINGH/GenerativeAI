llm = HuggingFacePipeline.from_model_id(
    model_id = "TinyLlama-1.1B-Chat-v1.0",
    task="text_generation",
    pipeline_kwargs=dict(
        max_new_tokens=255,
        do_sample=False,
        repetition_penalty=1.07
    )
)
model = ChatHuggingFace(llm=llm)
response = model.invoke("Tell 