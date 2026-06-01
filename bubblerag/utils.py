import numpy as np
import re
from typing import Dict, List
from hashlib import md5

def get_text_inside_tag(html_string: str, tag: str):
    # html_string 为待解析文本，tag为查找标签
    pattern = f"<{tag}>(.*?)<\/{tag}>"
    try:
        result = re.findall(pattern, html_string, re.DOTALL)
        return result
    except SyntaxError as e:
        raise ("Json Decode Error: {error}".format(error=e))

def compute_mdhash_id(content, prefix: str = ""):
    return prefix + md5(content.encode()).hexdigest()

def split_text(content:str,segment_length=350, overlap_length=50) -> List[str]:
        """
        将文本文件分割成多个片段，每个片段的长度为segment_length，相邻片段之间有overlap_length的重叠。

        参数:
        - content: 文本
        - segment_length: 每个片段的长度，默认为300
        - overlap_length: 相邻片段之间的重叠长度，默认为50

        返回:
        - 包含片段ID和片段内容的字典
        """
        chunks = {}  # 用于存储片段的字典

        text_segments = []  # 用于存储分割后的文本片段
        start_index = 0  # 初始化起始索引

        # 循环分割文本，直到剩余文本长度不足以形成新的片段
        while start_index + segment_length <= len(content):
            text_segments.append(content[start_index : start_index + segment_length])
            start_index += segment_length - overlap_length  # 更新起始索引，考虑重叠长度

        # 处理剩余的文本，如果剩余文本长度小于segment_length但大于0
        if start_index < len(content):
            text_segments.append(content[start_index:])

        return text_segments

def cosine_similarity(vec1, vec2):
    try:
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    except ZeroDivisionError:
        return 0.0

def parse_code(text: str, language: str = 'json') -> str:
    """
    Extract code blocks of a specific language from text.
    
    Args:
        text: The text containing code blocks
        language: The language of the code blocks to extract
        
    Returns:
        Extracted code as a string
    """

    pattern = rf"```{language}\s*([\s\S]*?)```" 
    matches = re.findall(pattern, text, re.DOTALL)
    
    if matches:
        # Return the first match, stripped of leading/trailing whitespace
        return matches[0].strip()

    # 2. Fallback: Find any code blocks if no language-specific blocks found
    # Match ```, then optional whitespace/newline, then capture content (.*?)
    pattern = r"```\s*([\s\S]*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    
    if matches:
        # Return the first match, stripped of leading/trailing whitespace
        return matches[0].strip()
    
    # If no code blocks found, return the original text
    return text