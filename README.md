# Multimodal retrieval and question answering over PDFs

An advanced Retrieval-Augmented Generation (RAG) system that processes PDF documents with both text and images, enabling intelligent question-answering using local LLMs via Ollama.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Ollama](https://img.shields.io/badge/Ollama-Required-orange.svg)

## ✨ Features

- 📄 **Text Extraction**: Intelligently chunks and embeds PDF text content
- 🖼️ **Image Processing**: Extracts and analyzes images from PDFs using vision models
- 🔍 **Multi-Query Search**: Automatically expands user queries into multiple sub-questions for comprehensive results
- 🤖 **Local LLM Integration**: Uses Ollama for privacy-focused, offline AI processing
- 📊 **Semantic Search**: Employs sentence transformers for accurate context retrieval
- 💾 **Beautiful Reports**: Generates formatted, timestamped reports for each query
- 🎨 **Image Description**: Leverages vision models to understand and search image content

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+** installed on your system
2. **Ollama** installed and running ([Install Ollama](https://ollama.ai))

### Required Ollama Models

Pull the necessary models:

```bash
ollama pull gpt-oss:120b-cloud
ollama pull devstral-small-2:24b-cloud
```

### Installation

1. Clone this repository:
```bash
git clone https://github.com/amirhoseinnaderali-pixel/Multimodal_Rag.git
cd Multimodal_Rag
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure Ollama is running:
```bash
# Ollama should be accessible at http://localhost:11434
ollama serve
```

### Usage

Run the script with a PDF file:

```bash
python pdf_rag.py path/to/your/document.pdf
```

Or run without arguments and provide the path when prompted:

```bash
python pdf_rag.py
```

### Interactive Q&A

Once the PDF is processed, you can ask questions:

```
❓ Your question: What are the main topics covered in this document?
❓ Your question: Describe the charts shown in the document
❓ Your question: quit  # Exit the program
```

## 🛠️ Configuration

Edit the configuration variables in the script to customize models:

```python
LLM_MODEL = "gpt-oss:120b-cloud"              # Main answering model
EMBED_MODEL = "all-MiniLM-L6-v2"              # Embedding model
VISION_MODEL = "devstral-small-2:24b-cloud"   # Image description model
QUERY_EXPANSION_MODEL = "gpt-oss:120b-cloud"  # Query expansion model
OLLAMA_BASE_URL = "http://localhost:11434"    # Ollama server URL
```

## 📁 Project Structure

```
pdf-image-rag/
├── pdf_rag.py              # Main application script
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
└── output_reports/        # Generated reports (auto-created)
    ├── *.txt             # Text reports
    └── images/           # Extracted images
```

## 📊 How It Works

1. **PDF Processing**
   - Extracts text and chunks it into manageable pieces
   - Renders PDF pages as images
   - Generates embeddings for all content

2. **Vision Analysis**
   - Processes images using vision-capable LLM
   - Creates searchable descriptions of visual content

3. **Query Expansion**
   - Transforms user questions into multiple focused sub-queries
   - Increases retrieval accuracy and coverage

4. **Semantic Search**
   - Uses cosine similarity to find relevant text chunks
   - Matches image descriptions with query context

5. **Answer Generation**
   - Combines retrieved context (text + images)
   - Generates comprehensive answers using LLM

## 📝 Example Output

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                     PDF QUESTION ANSWERING REPORT                            ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

┌─ METADATA ──────────────────────────────────────────────────────────────────┐
│ PDF Document    : research_paper.pdf                                        │
│ Generated       : 2024-02-09 14:30:45                                       │
│ Total Results   : 5                                                         │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 🔧 Advanced Features

### Custom Chunk Size

Modify text extraction parameters:

```python
chunks = rag.extract_text_from_pdf(pdf_path, chunk_size=1000)  # Larger chunks
```

### Adjust Search Results

Change the number of results per query:

```python
results = rag.search(query, top_k=10)  # Get more results
```

### Image Quality

Modify DPI for image extraction:

```python
pix = page.get_pixmap(dpi=300)  # Higher quality images
```

## 🐛 Troubleshooting

### Ollama Connection Error
```
⚠️ Error in chat completion: Connection refused
```
**Solution**: Ensure Ollama is running with `ollama serve`

### Model Not Found
```
⚠️ Error: model 'gpt-oss:120b-cloud' not found
```
**Solution**: Pull the model with `ollama pull gpt-oss:120b-cloud`

### Memory Issues
For large PDFs, reduce chunk size or process fewer pages at once.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ollama](https://ollama.ai) for local LLM infrastructure
- [Sentence Transformers](https://www.sbert.net/) for embeddings
- [PyMuPDF](https://pymupdf.readthedocs.io/) for PDF processing
- [Pillow](https://python-pillow.org/) for image handling

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Made with ❤️ for intelligent document processing**
