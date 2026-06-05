from typing import List, Dict, Any


def chunk_text(pages: List[Dict[str, Any]], chunk_size: int = 500) -> List[Dict[str, Any]]:
    """
    Splits text from pages into non-overlapping chunks.
    Accumulates words until the chunk_size limit is reached to avoid splitting words.
    """
    chunks = []
    
    for page in pages:
        text = page["text"]
        source = page["source"]
        page_num = page["page_num"]
        
        words = text.split()
        current_chunk = []
        current_length = 0
        chunk_idx = 0
        
        for word in words:
            word_len = len(word)
            if current_length + word_len + (1 if current_length > 0 else 0) > chunk_size and current_chunk:
                chunk_str = " ".join(current_chunk)
                chunks.append({
                    "text": chunk_str,
                    "metadata": build_chunk_metadata(source, page_num, chunk_idx)
                })
                chunk_idx += 1
                current_chunk = [word]
                current_length = word_len
            else:
                current_chunk.append(word)
                current_length += word_len + (1 if current_length > 0 else 0)
                
        if current_chunk:
            chunk_str = " ".join(current_chunk)
            chunks.append({
                "text": chunk_str,
                "metadata": build_chunk_metadata(source, page_num, chunk_idx)
            })
            
    return chunks

def build_chunk_metadata(source: str, page_num: int, chunk_idx: int) -> dict:
    return {
        'source': source,
        'page_num': page_num,
        'chunk_idx': chunk_idx,
        'chunk_id': f"{source}_p{page_num}_c{chunk_idx}"
    }
