from __future__ import annotations

import os
from typing import Any
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding
import fasttext
import re
import nltk
import pathlib
# nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize

DATA_PATH = (pathlib.Path(__file__).resolve().parent.parent) / "data"
MODEL_PATH = (pathlib.Path(__file__).resolve().parent.parent) / "models"

def run_extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    
    try:
        html_str = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        html_type = detect_encoding(html_bytes)
        html_str = html_bytes.decode(html_type,"ignore")
    text = extract_plain_text(html_str)
    return text
        



def run_identify_language(text: str) -> tuple[Any, float]:
    model_path = "/home/chenkaixu/assignment4-data/models/lid.176.bin"
    model = fasttext.load_model(model_path)
    clean_text = " ".join(text.splitlines())  # 去掉换行符
    clean_text = clean_text.strip()    #去掉首尾空格
    labels, probs = model.predict(clean_text,k = 1)
    lang = labels[0].replace("__label__","")
    if lang.startswith("zh"):
        lang = "zh"
    return lang,probs[0]


def run_mask_emails(text: str) -> tuple[str, int]:
    
    pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    new_text, count = re.subn(pattern, "|||EMAIL_ADDRESS|||", text)
    return new_text, count


def run_mask_phone_numbers(text: str) -> tuple[str, int]:
    pattern = r'''
        (\+1\s?)?                # 可选国家码 +1
        (\()?(\d{3})(\))?        # 区号，可带括号
        [\s.-]?                  # 分隔符 空格 . 或 -
        (\d{3})                  # 三位数
        [\s.-]?                  # 分隔符
        (\d{4})                  # 四位数
    '''
    
    # 使用 re.VERBOSE 支持多行注释正则
    new_text, count = re.subn(pattern, "|||PHONE_NUMBER|||", text, flags=re.VERBOSE)
    
    return new_text, count



def run_mask_ips(text: str) -> tuple[str, int]:
    pattern = r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}" \
          r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
    new_text, count = re.subn(pattern, "|||IP_ADDRESS|||", text)
    return new_text, count



def run_classify_nsfw(text: str) -> tuple[Any, float]:
    model_path = "/home/chenkaixu/assignment4-data/data/jigsaw_fasttext_bigrams_nsfw_final.bin"
    model = fasttext.load_model(model_path)
    clean_text = " ".join(text.splitlines())  # 去掉换行符
    clean_text = clean_text.strip()    #去掉首尾空格
    labels, probs = model.predict(clean_text)
    lang = labels[0].replace("__label__","")
    return lang,probs[0]
    raise NotImplementedError


def run_classify_toxic_speech(text: str) -> tuple[Any, float]:
    model_path = "/home/chenkaixu/assignment4-data/models/jigsaw_fasttext_bigrams_hatespeech_final.bin"
    model = fasttext.load_model(model_path)
    clean_text = " ".join(text.splitlines())  # 去掉换行符
    clean_text = clean_text.strip()    #去掉首尾空格
    labels, probs = model.predict(text,k=1)
    lang = labels[0].replace("__label__","")
    return lang,probs[0]
    raise NotImplementedError


def run_classify_quality(text: str) -> tuple[Any, float]:
    model_path = os.path.join(MODEL_PATH, "quality_classifier.ftz")
    model = fasttext.load_model(model_path)
    clean_text = " ".join(text.splitlines())  # 去掉换行符
    clean_text = clean_text.strip()    #去掉首尾空格
    labels, probs = model.predict(clean_text,k=1)
    lang = labels[0].replace("__label__","")
    return lang,probs[0]
    raise NotImplementedError


def run_gopher_quality_filter(text: str) -> bool:
    # 用分词器将text进行分词
    words = word_tokenize(text)
    num_words = len(words)
    # 单词少于50或者大于100000
    if num_words< 50 or num_words>100000:
        return False
    # 平均单词长度不在3-8之间
    words_len = [len(word) for word in words]
    len_mean = sum(words_len)/ num_words if num_words != 0 else 0
    if len_mean<3 or len_mean>8:
        return False
    # 超过30%的行以省略号结尾
    lines = text.splitlines()
    if lines:
        lines_with_ellipsis = sum([1 for line in lines if line.strip().endswith("...")])
        if lines_with_ellipsis/len(lines) > 0.3:
            return False
    # 少于 80% 的单词至少包含一个字母字符 
    words_with_alpha = sum([1 for word in words if re.search("[a-zA-Z]",word)])
    if num_words == 0 or words_with_alpha/num_words < 0.8:
        return False
    return True
    raise NotImplementedError


def run_exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
):
    raise NotImplementedError


def run_minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
):
    raise NotImplementedError
