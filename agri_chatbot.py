from transformers import pipeline
import gradio as gr

# Load the question-answering pipeline
qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2")

# Agriculture context
agri_context = """
Agriculture is the science and art of cultivating plants and livestock. Farmers use fertilizers like urea, DAP (Di-ammonium Phosphate), and potash to improve soil fertility.
Common irrigation methods include drip irrigation, sprinkler irrigation, and canal systems. 
Pest control can be achieved using natural pesticides like neem oil or chemical ones like malathion. 
Crops are divided into Kharif (monsoon crops like rice, maize) and Rabi (winter crops like wheat, barley).
Soil testing is important to understand nutrient needs. Organic farming avoids synthetic chemicals and focuses on natural compost and manure.
"""

# Function to answer questions
def answer_agriculture_question(question):
    result = qa_pipeline({
        'question': question,
        'context': agri_context
    })
    return result['answer']

# Gradio interface
interface = gr.Interface(
    fn=answer_agriculture_question,
    inputs=gr.Textbox(lines=2, placeholder="Ask your farming/agriculture question...", label="You"),
    outputs=gr.Textbox(label="AgriBot"),
    title="Agriculture Assistant Chatbot",
    description="Ask questions about crops, fertilizers, pest control, irrigation, and more."
)

# Launch the app
if _name_ == "_main_":
    interface.launch()