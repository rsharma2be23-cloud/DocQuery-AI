import fitz
import os
from .metadata import compute_document_hash, build_document_metadata
from .scope import scoped
from .config import IMAGES_DIR

def extract_text_and_images(pdf_path: str):
    """
    Extracts text using heuristics AND extracts raw images/graphs,
    saving them locally for document compilation.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Could not find the PDF at: {pdf_path}")

    # Create an images directory
    img_dir = scoped(IMAGES_DIR)
    os.makedirs(img_dir, exist_ok=True)
    
    # Compute deterministic document hash (SHA-256)
    file_hash = compute_document_hash(pdf_path)
    # Build base document metadata
    doc_meta = build_document_metadata(pdf_path, os.path.basename(pdf_path))
    # Replace hash in metadata if needed (already included)
    pages = []
    saved_image_paths = []

    try:
        doc = fitz.open(pdf_path)
        title = ((doc.metadata or {}).get("title") or "").strip()
        if title:
            doc_meta["title"] = title
        outline = iter(doc.get_toc())
        entry = next(outline, None)
        headings = {}
    # Use document metadata from build_document_metadata (doc_meta already set)
        
        for page_num in range(len(doc)):
            while entry and entry[2] <= page_num + 1:
                level, heading, destination = entry
                if destination > 0 and heading.strip():
                    headings = {depth: value for depth, value in headings.items() if depth < level}
                    headings[level] = heading
                entry = next(outline, None)
            page = doc.load_page(page_num)
            
            # --- 1. EXTRACT TEXT ---
            blocks = page.get_text("blocks")
            text_blocks = [b for b in blocks if b[6] == 0]
            text_blocks.sort(key=lambda b: (round(b[0] / 100), b[1]))
            
            page_text = []
            for block in text_blocks:
                clean_text = block[4].replace("-\n", "").strip()
                page_text.append(clean_text)
            
            page_content = "\n".join(page_text)
                
            # --- 2. EXTRACT IMAGES/GRAPHS ---
            image_list = page.get_images(full=True)
            page_images = []
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                # Filter out tiny icons or noise (less than 10kb)
                if len(image_bytes) > 10240:
                    img_filename = f"graph_{file_hash[:8]}_p{page_num+1}_{img_index}.{image_ext}"
                    img_filepath = os.path.join(img_dir, img_filename)
                    
                    with open(img_filepath, "wb") as f:
                        f.write(image_bytes)
                    saved_image_paths.append(img_filepath)
                    page_images.append(img_filepath)
            
            record = {"page_num": page_num + 1, "text": page_content, "images": page_images}
            if headings:
                ordered = [headings[depth] for depth in sorted(headings)]
                record.update(section=ordered[0], heading=ordered[-1])
                if len(ordered) > 1:
                    record["subsection"] = ordered[1]
            pages.append(record)
                
        doc.close()
        return pages, saved_image_paths, doc_meta
        
    except Exception as e:
        print(f"Error parsing PDF: {str(e)}")
        return [], [], {}
