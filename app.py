import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "Helsinki-NLP/opus-mt-en-fr"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def translate(text):
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model.generate(**inputs)

    translation = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return translation

app = gr.Interface(
    fn=translate,
    inputs="text",
    outputs="text",
    title="English to French Translator"
)

app.launch()