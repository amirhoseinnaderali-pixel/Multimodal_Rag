import requests
import base64
import json
import os
import sys
from typing import List, Dict, Tuple
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
import io
from sentence_transformers import SentenceTransformer
from datetime import datetime

# Configuration
LLM_MODEL = "gpt-oss:120b-cloud"  # مدل پاسخگویی نهایی
EMBED_MODEL = "all-MiniLM-L6-v2"
VISION_MODEL = "devstral-small-2:24b-cloud"
QUERY_EXPANSION_MODEL = "gpt-oss:120b-cloud"
OLLAMA_BASE_URL = "http://localhost:11434"

# Initialize embedding model globally
print(f"🔄 Loading embedding model: {EMBED_MODEL}...")
embedding_model = SentenceTransformer(EMBED_MODEL)
print(f"✓ Embedding model loaded!\n")


def chat_completion(model: str, prompt: str) -> str:
    """Send a completion request to Ollama API"""
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=(30, 120)
        )
        resp.raise_for_status()
        
        result = resp.json()
        return result.get('response', '')
    except Exception as e:
        print(f"⚠️  Error in chat completion: {e}")
        return ""


def expand_query(original_query: str) -> List[str]:
    """
    تبدیل یک سوال به چندین سوال دقیق‌تر و سرفصل‌های مرتبط
    """
    print(f"\n🔄 Expanding query with {QUERY_EXPANSION_MODEL}...")
    
    prompt = f"""You are a helpful assistant that expands user questions into multiple specific sub-questions and topics.

Original Question: "{original_query}"

Task: Break down this question into 3-5 specific sub-questions or search queries that would help find comprehensive information to answer the original question. Each sub-question should focus on a different aspect.

Format your response as a JSON array of strings, like this:
["sub-question 1", "sub-question 2", "sub-question 3"]

Only output the JSON array, nothing else."""

    response = chat_completion(QUERY_EXPANSION_MODEL, prompt)
    
    if not response:
        print("⚠️  Query expansion failed, using original query")
        return [original_query]
    
    try:
        # Try to parse JSON response
        # Clean up response if it has markdown code blocks
        cleaned_response = response.strip()
        if cleaned_response.startswith("```json"):
            cleaned_response = cleaned_response[7:]
        if cleaned_response.startswith("```"):
            cleaned_response = cleaned_response[3:]
        if cleaned_response.endswith("```"):
            cleaned_response = cleaned_response[:-3]
        cleaned_response = cleaned_response.strip()
        
        expanded_queries = json.loads(cleaned_response)
        
        if isinstance(expanded_queries, list) and len(expanded_queries) > 0:
            print(f"\n✓ Expanded into {len(expanded_queries)} sub-queries:")
            for i, q in enumerate(expanded_queries, 1):
                print(f"  {i}. {q}")
            return expanded_queries
        else:
            print("⚠️  Invalid expansion format, using original query")
            return [original_query]
            
    except json.JSONDecodeError as e:
        print(f"⚠️  Could not parse expanded queries: {e}")
        print(f"Raw response: {response[:200]}...")
        return [original_query]


class PDFImageRAG:
    def __init__(self, output_dir: str = "output_reports"):
        self.text_chunks = []
        self.text_embeddings = []
        self.image_descriptions = []
        self.image_embeddings = []
        self.images = []
        self.output_dir = output_dir
        self.pdf_name = ""
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
    def extract_text_from_pdf(self, pdf_path: str, chunk_size: int = 500) -> List[Dict]:
        """Extract and chunk text from PDF"""
        print(f"\n📄 Extracting text from: {pdf_path}")
        doc = fitz.open(pdf_path)
        chunks = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            # Simple chunking by size
            words = text.split()
            for i in range(0, len(words), chunk_size):
                chunk_text = ' '.join(words[i:i + chunk_size])
                if chunk_text.strip():
                    chunks.append({
                        'text': chunk_text,
                        'page': page_num + 1,
                        'type': 'text'
                    })
        
        doc.close()
        print(f"✓ Extracted {len(chunks)} text chunks")
        return chunks
    
    def extract_images_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract images from PDF pages"""
        print(f"\n🖼️  Extracting images from: {pdf_path}")
        doc = fitz.open(pdf_path)
        images_data = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            # Render the page to an image (pixmap)
            pix = page.get_pixmap(dpi=200)  # 200 DPI for decent quality
            img_bytes = pix.tobytes("jpg")  # Save as JPEG

            # Convert to PIL Image
            image = Image.open(io.BytesIO(img_bytes))

            images_data.append({
                'image_bytes': img_bytes,
                'image': image,
                'page': page_num + 1,
                'index': 0,  # since each page becomes one image
                'type': 'image'
            })

        doc.close()
        print(f"✓ Extracted {len(images_data)} images")
        return images_data
    
    def get_image_description(self, image_bytes: bytes, prompt: str = "Describe this image in detail.") -> str:
        """Get image description using Ollama vision model"""
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        url = f"{OLLAMA_BASE_URL}/api/generate"
        data = {
            "model": VISION_MODEL,
            "prompt": prompt,
            "images": [image_base64],
            "stream": False
        }
        
        try:
            response = requests.post(url, json=data, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get('response', '')
        except requests.exceptions.Timeout:
            print(f"⚠️  Timeout describing image")
            return ""
        except Exception as e:
            print(f"⚠️  Error describing image: {e}")
            return ""
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding using Hugging Face SentenceTransformer"""
        try:
            if not text or not text.strip():
                return np.array([])
            embedding = embedding_model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            print(f"⚠️  Error getting embedding: {e}")
            return np.array([])
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        if len(vec1) == 0 or len(vec2) == 0:
            return 0.0
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def process_pdf(self, pdf_path: str):
        """Main processing function for PDF"""
        self.pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
        
        print("\n" + "="*60)
        print("🚀 Starting PDF Processing")
        print("="*60)
        
        # Extract text
        text_chunks = self.extract_text_from_pdf(pdf_path)
        self.text_chunks = text_chunks
        
        # Embed text chunks
        print("\n📊 Embedding text chunks...")
        if text_chunks:
            texts = [chunk['text'] for chunk in text_chunks]
            self.text_embeddings = embedding_model.encode(
                texts, 
                convert_to_numpy=True,
                show_progress_bar=True,
                batch_size=32
            )
            print(f"✓ Embedded {len(self.text_embeddings)} text chunks")
        
        # Extract images
        images_data = self.extract_images_from_pdf(pdf_path)
        
        # Describe and embed images
        if images_data:
            print("\n🎨 Describing and embedding images...")
            
            for i, img_data in enumerate(images_data):
                print(f"  Processing image {i + 1}/{len(images_data)} (Page {img_data['page']})...")
                
                # Get description
                description = self.get_image_description(img_data['image_bytes'])
                
                if description and description.strip():
                    # Get embedding for description
                    embedding = self.get_embedding(description)
                    
                    if len(embedding) > 0:
                        # Store everything together
                        self.image_descriptions.append({
                            'description': description,
                            'page': img_data['page'],
                            'index': img_data['index']
                        })
                        
                        self.image_embeddings.append(embedding)
                        self.images.append(img_data)
                        
                        print(f"  ✓ Image {i + 1}: {description[:100]}...")
                    else:
                        print(f"  ⚠️  Failed to embed description for image {i + 1}")
                else:
                    print(f"  ⚠️  No description for image {i + 1}")
            
            # Convert embeddings list to numpy array
            if self.image_embeddings:
                self.image_embeddings = np.array(self.image_embeddings)
                print(f"\n✓ Successfully embedded {len(self.image_embeddings)} images")
        
        print("\n" + "="*60)
        print("✅ Processing Complete!")
        print(f"📊 Total text chunks: {len(self.text_chunks)}")
        print(f"🖼️  Total images processed: {len(self.images)}")
        print("="*60)
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Search for relevant text and images"""
        print(f"\n🔍 Searching for: '{query}'")
        
        # Get query embedding
        query_embedding = self.get_embedding(query)
        if len(query_embedding) == 0:
            print("⚠️  Could not create query embedding")
            return []
        
        results = []
        
        # Search in text chunks
        if len(self.text_chunks) > 0 and len(self.text_embeddings) > 0:
            for i, (chunk, embedding) in enumerate(zip(self.text_chunks, self.text_embeddings)):
                if len(embedding) > 0:
                    similarity = self.cosine_similarity(query_embedding, embedding)
                    results.append({
                        'content': chunk['text'],
                        'page': chunk['page'],
                        'type': 'text',
                        'similarity': float(similarity)
                    })
        
        # Search in image descriptions
        if len(self.image_descriptions) > 0 and len(self.image_embeddings) > 0:
            for i, (img_desc, embedding) in enumerate(zip(self.image_descriptions, self.image_embeddings)):
                if len(embedding) > 0:
                    similarity = self.cosine_similarity(query_embedding, embedding)
                    results.append({
                        'content': img_desc['description'],
                        'page': img_desc['page'],
                        'type': 'image',
                        'image_index': i,
                        'similarity': float(similarity)
                    })
        
        # Sort by similarity
        results.sort(key=lambda x: x['similarity'], reverse=True)
        
        return results[:top_k]
    
    def search_multi_query(self, queries: List[str], top_k_per_query: int = 2) -> List[Dict]:
        """
        جستجو با چندین query و ترکیب نتایج
        """
        all_results = []
        seen_content = set()
        
        for query in queries:
            results = self.search(query, top_k=top_k_per_query)
            
            # Add unique results
            for result in results:
                # Create a simple hash to avoid duplicates
                content_hash = f"{result['type']}_{result['page']}_{result['content'][:50]}"
                
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    all_results.append(result)
        
        # Re-sort all results by similarity
        all_results.sort(key=lambda x: x['similarity'], reverse=True)
        
        # Return top results overall
        return all_results[:top_k_per_query * 2]  # Get more results from multi-query
    
    def answer_question(self, query: str, context_results: List[Dict]) -> str:
        """Generate answer using LLM with context"""
        # Build context from results
        context_parts = []
        for result in context_results:
            if result['type'] == 'text':
                context_parts.append(f"[Text from page {result['page']}]: {result['content']}")
            else:
                context_parts.append(f"[Image from page {result['page']}]: {result['content']}")
        
        context = "\n\n".join(context_parts)
        
        # Create prompt
        prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {query}

Answer:"""
        
        # Call Ollama
        url = f"{OLLAMA_BASE_URL}/api/generate"
        data = {
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=data, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result.get('response', '')
        except Exception as e:
            print(f"⚠️  Error generating answer: {e}")
            return "Sorry, I couldn't generate an answer."
    
    def create_beautiful_report(self, query: str, expanded_queries: List[str], 
                               results: List[Dict], answer: str) -> str:
        """
        ایجاد گزارش زیبا و فرمت شده
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Create header
        report = []
        report.append("╔" + "═" * 78 + "╗")
        report.append("║" + " " * 78 + "║")
        report.append("║" + "PDF QUESTION ANSWERING REPORT".center(78) + "║")
        report.append("║" + " " * 78 + "║")
        report.append("╚" + "═" * 78 + "╝")
        report.append("")
        
        # Metadata section
        report.append("┌─ METADATA " + "─" * 66 + "┐")
        report.append(f"│ PDF Document    : {self.pdf_name:<61} │")
        report.append(f"│ Generated       : {timestamp:<61} │")
        report.append(f"│ Total Results   : {len(results):<61} │")
        report.append("└" + "─" * 78 + "┘")
        report.append("")
        
        # Question section
        report.append("┌─ ORIGINAL QUESTION " + "─" * 57 + "┐")
        report.append("│" + " " * 78 + "│")
        
        # Wrap long questions
        question_lines = self._wrap_text(query, 74)
        for line in question_lines:
            report.append(f"│  {line:<76}│")
        
        report.append("│" + " " * 78 + "│")
        report.append("└" + "─" * 78 + "┘")
        report.append("")
        
        # Expanded queries section (if applicable)
        if len(expanded_queries) > 1:
            report.append("┌─ EXPANDED SUB-QUERIES " + "─" * 54 + "┐")
            report.append("│" + " " * 78 + "│")
            for i, eq in enumerate(expanded_queries, 1):
                wrapped = self._wrap_text(f"{i}. {eq}", 74)
                for line in wrapped:
                    report.append(f"│  {line:<76}│")
                if i < len(expanded_queries):
                    report.append("│" + " " * 78 + "│")
            report.append("│" + " " * 78 + "│")
            report.append("└" + "─" * 78 + "┘")
            report.append("")
        
        # Search results section
        report.append("┌─ RETRIEVED CONTEXT " + "─" * 57 + "┐")
        report.append("")
        
        for i, result in enumerate(results, 1):
            result_type = "📄 TEXT" if result['type'] == 'text' else "🖼️  IMAGE"
            similarity_bar = self._create_similarity_bar(result['similarity'])
            
            report.append(f"  [{i}] {result_type} CHUNK │ Page {result['page']} │ Similarity: {result['similarity']:.3f}")
            report.append(f"  {similarity_bar}")
            report.append("  " + "─" * 76)
            
            # Wrap content
            content_lines = self._wrap_text(result['content'], 74)
            for line in content_lines[:15]:  # Limit to first 15 lines
                report.append(f"  {line}")
            
            if len(content_lines) > 15:
                report.append(f"  ... ({len(content_lines) - 15} more lines)")
            
            report.append("")
        
        report.append("└" + "─" * 78 + "┘")
        report.append("")
        
        # Answer section
        report.append("┌─ GENERATED ANSWER " + "─" * 58 + "┐")
        report.append("│" + " " * 78 + "│")
        
        answer_lines = self._wrap_text(answer, 74)
        for line in answer_lines:
            report.append(f"│  {line:<76}│")
        
        report.append("│" + " " * 78 + "│")
        report.append("└" + "─" * 78 + "┘")
        report.append("")
        
        # Footer
        report.append("╔" + "═" * 78 + "╗")
        report.append("║" + " " * 78 + "║")
        report.append("║" + "End of Report".center(78) + "║")
        report.append("║" + " " * 78 + "║")
        report.append("╚" + "═" * 78 + "╝")
        
        return "\n".join(report)
    
    def _wrap_text(self, text: str, width: int) -> List[str]:
        """
        Wrap text to specified width
        """
        words = text.split()
        lines = []
        current_line = []
        current_length = 0
        
        for word in words:
            word_length = len(word)
            
            if current_length + word_length + len(current_line) <= width:
                current_line.append(word)
                current_length += word_length
            else:
                if current_line:
                    lines.append(" ".join(current_line))
                current_line = [word]
                current_length = word_length
        
        if current_line:
            lines.append(" ".join(current_line))
        
        return lines if lines else [""]
    
    def _create_similarity_bar(self, similarity: float, width: int = 40) -> str:
        """
        Create a visual similarity bar
        """
        filled = int(similarity * width)
        empty = width - filled
        
        bar = "█" * filled + "░" * empty
        percentage = similarity * 100
        
        return f"  [{bar}] {percentage:.1f}%"
    
    def save_report_to_file(self, report_content: str, query: str) -> str:
        """
        Save report to a text file with timestamp
        """
        # Create safe filename from query
        safe_query = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in query)
        safe_query = safe_query[:50]  # Limit length
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.pdf_name}_{safe_query}_{timestamp}.txt"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        return filepath
    
    def display_results(self, query: str, expanded_queries: List[str], 
                       results: List[Dict], answer: str):
        """Display search results and answer, and save to file"""
        
        # Create beautiful report
        report_content = self.create_beautiful_report(query, expanded_queries, results, answer)
        
        # Print to console
        print("\n" + report_content)
        
        # Save to file
        filepath = self.save_report_to_file(report_content, query)
        print(f"\n💾 Report saved to: {filepath}")
        
        # Save images if any
        for i, result in enumerate(results, 1):
            if result['type'] == 'image' and 'image_index' in result:
                try:
                    img_index = result['image_index']
                    if 0 <= img_index < len(self.images):
                        img_data = self.images[img_index]
                        
                        # Create images subdirectory
                        images_dir = os.path.join(self.output_dir, "images")
                        os.makedirs(images_dir, exist_ok=True)
                        
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_path = os.path.join(images_dir, 
                                                  f"{self.pdf_name}_result_{i}_page_{result['page']}_{timestamp}.png")
                        img_data['image'].save(output_path)
                        print(f"   🖼️  Image saved: {output_path}")
                except Exception as e:
                    print(f"   ⚠️  Could not save image: {e}")


def main():
    # Check if PDF path is provided
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = input("Enter PDF path: ").strip()
    
    if not os.path.exists(pdf_path):
        print(f"❌ Error: File '{pdf_path}' not found!")
        return
    
    # Initialize RAG system
    rag = PDFImageRAG(output_dir="output_reports")
    
    # Process PDF
    rag.process_pdf(pdf_path)
    
    # Interactive Q&A loop
    print("\n" + "="*60)
    print("💬 Interactive Q&A (type 'quit' to exit)")
    print("="*60)
    
    while True:
        query = input("\n❓ Your question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not query:
            continue
        
        # Expand query into multiple sub-queries
        expanded_queries = expand_query(query)
        
        # Search using all expanded queries
        if len(expanded_queries) > 1:
            print(f"\n🔍 Searching with {len(expanded_queries)} expanded queries...")
            results = rag.search_multi_query(expanded_queries, top_k_per_query=2)
        else:
            results = rag.search(query, top_k=5)
        
        if not results:
            print("❌ No relevant results found.")
            continue
        
        # Generate answer using original query (not expanded)
        answer = rag.answer_question(query, results)
        
        # Display results and save to file
        rag.display_results(query, expanded_queries, results, answer)


if __name__ == "__main__":
    main()