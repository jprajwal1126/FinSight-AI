import os
import json

from constants import app_constant as constants
from flask import Flask, send_from_directory, request, jsonify
from flask_cors import CORS

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from huggingface_hub import login

hf_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
if hf_token:
    login(hf_token)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
CORS(app, origins=['http://localhost:4200', 'http://localhost:8080', 'http://127.0.0.1:4200', 'http://127.0.0.1:8080'])

_vector_db = None
_dataset_cache = None


def get_dataset():
    """Load and cache the research paper dataset."""
    global _dataset_cache
    if _dataset_cache is None:
        dataset_path = os.path.join(BASE_DIR, 'stockDataset.json')
        with open(dataset_path, 'rb') as file:
            _dataset_cache = json.load(file)
    return _dataset_cache


def get_vector_db():
    """Lazily initialize and cache the Chroma vector store and embeddings model."""
    global _vector_db
    if _vector_db is None:
        persist_directory = constants['persist_directory']
        embedding_model = constants['embedding_model']
        db_dir = os.path.abspath(os.path.join(BASE_DIR, persist_directory))
        embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        _vector_db = Chroma(persist_directory=db_dir, embedding_function=embeddings)
    return _vector_db


@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'ok',
        'service': 'FinSight.ai'
    })


@app.route('/favicon.ico')
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, 'static'),
        'favicon.ico',
        mimetype='image/vnd.microsoft.icon'
    )


@app.route('/recommendation', methods=['GET'])
def generate_recommendation_prompt():
    question = (request.args.get('question') or '').strip()
    if not question:
        return jsonify({'error': 'Query parameter "question" is required.'}), 400

    top_k = max(1, min(request.args.get('k', default=3, type=int), 10))
    document_data = find_documents(question, k=top_k)
    documents = get_documents_with_abstracts(document_data)
    prompt = create_recommendation_prompt(question, documents)
    return jsonify({
        'prompt': prompt,
        'documentList': documents
    })


@app.route('/qa', methods=['GET'])
def get_qa():
    question = (request.args.get('question') or '').strip()
    if not question:
        return jsonify({'error': 'Query parameter "question" is required.'}), 400

    top_k = max(1, min(request.args.get('k', default=3, type=int), 10))
    document_data = find_documents(question, k=top_k)
    prompt = create_qa_prompt(question, document_data)
    return jsonify({
        'prompt': prompt,
        'context': document_data
    })


def find_documents(question, k=3):
    vector_db = get_vector_db()
    result_docs = vector_db.similarity_search(question, k=k)
    dataset = get_dataset()

    docs = []
    for doc in result_docs:
        doc_id = doc.metadata['doc_id']
        obj = {
            'page_content': process_text(doc.page_content),
            'metadata': {
                'doc_id': doc_id,
                'title': process_text(doc.metadata['title']),
                'link': dataset[doc_id - 1]['link']
            }
        }
        docs.append(obj)

    return {
        'doc_count': len(docs),
        'documents': docs
    }


def get_documents_with_abstracts(document_data):
    final_documents = []
    dataset = get_dataset()

    for doc in document_data['documents']:
        doc_id = doc['metadata']['doc_id']
        final_documents.append({
            'doc_id': doc_id,
            'title': doc['metadata']['title'],
            'abstract': dataset[doc_id - 1]['abstract'],
            'link': dataset[doc_id - 1]['link']
        })

    return final_documents


def process_text(text):
    return text.replace('\n', '').replace('\t', '').strip()


def create_qa_prompt(question, context):
    prompt = (
        "Use the following pieces of articles to answer the question at the end.\n"
        "For each article, you are provided with the docId, title and its page content. "
        "You need to use the information of the title and the page content for your response.\n"
        "If you have any prior information about that article, you can use that in framing the answer.\n"
        "If you don't know the answer, just say that you don't know, don't try to make up an answer. "
        "Keep the answer as meaningful as possible.\n"
    )
    prompt_2 = ""
    for doc in context['documents']:
        prompt_2 += (
            f"DocId: {doc['metadata']['doc_id']}\n"
            f"Title: {doc['metadata']['title']}\n"
            f"Page Content: {doc['page_content']}\n"
        )

    question_prompt = f"\nQuestion: {question}\nHelpful Answer:\n"
    return prompt + prompt_2 + question_prompt


def create_recommendation_prompt(question, documents):
    prompt = (
        "You are a recommendation system which recommends why certain papers are referred based on search. "
        "You are given the following things:\n"
        "1. The question asked by the user\n"
        "2. The top matching papers relevant to the user question and for each paper, you are given its docId, title, and abstract.\n"
        "Return a brief summary of the user's question based on the research papers provided and their corresponding title and abstract.\n"
        "Along with this, also state why each of these papers is relevant to the question asked by the user.\n"
        f"User Question: {question}\n"
        "Papers:\n"
    )

    documents_prompt = ""
    for doc in documents:
        documents_prompt += (
            f"DocId: {doc['doc_id']}\n"
            f"Title: {doc['title']}\n"
            f"Abstract: {doc['abstract']}\n"
        )
    return prompt + documents_prompt
