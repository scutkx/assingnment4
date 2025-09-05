
import gzip
import random
from textwrap import indent

import test
import os
from adapters import *
from warcio.archiveiterator import ArchiveIterator
from bs4 import BeautifulSoup
from tqdm import tqdm
import requests
from warcio.warcwriter import WARCWriter
from warcio.statusandheaders import StatusAndHeaders
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATA_PATH = (pathlib.Path(__file__).resolve().parent.parent) / "data"
MODEL_PATH = (pathlib.Path(__file__).resolve().parent.parent) / "models"

def generate_wet_from_warc(warc_path,wet_path):
    i = 0
    with gzip.open(warc_path, 'rb') as stream, gzip.open(wet_path, 'wt', encoding='utf-8') as wet_out:
        for record in ArchiveIterator(stream):
            if record.rec_type == 'response':
                payload = record.content_stream().read()
                try:
                    # HTML 解析
                    html = payload.decode('utf-8', errors='ignore')
                    soup = BeautifulSoup(html, 'html.parser')
                    text = soup.get_text(separator="\n", strip=True)

                    # 写入 WET 格式（简化版，只保留 URL + 文本）
                    wet_out.write("WARC/1.0\n")
                    wet_out.write(f"WARC-Type: conversion\n")
                    wet_out.write(f"WARC-Target-URI: {record.rec_headers.get_header('WARC-Target-URI')}\n")
                    wet_out.write("\n")
                    wet_out.write(text + "\n\n")
                    i += 1
                    if i >= 5:
                        break
                except Exception as e:
                    print("Error processing record:", e)

def test_extract_text_from_html_bytes(warc_path):
    i = 0 
    with gzip.open(warc_path, 'rb') as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type == 'response':  # 只取网页响应
                payload = record.content_stream().read()
                try:
                    text = run_extract_text_from_html_bytes(payload)
                    print("URL:", record.rec_headers.get_header('WARC-Target-URI'))
                    print("HTML snippet:",text)  # 只打印前500字符
                    print("="*80)
                    i += 1
                    if i >= 5:
                        break
                except Exception as e:
                    print("Decode error:", e)

def identify_language(warc_path):
    i = 0 
    with gzip.open(warc_path, 'rb') as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type == 'response':  # 只取网页响应
                payload = record.content_stream().read()
                try:
                    text = run_extract_text_from_html_bytes(payload)
                    lang, prob = run_identify_language(text)
                    if prob < 0.7:
                        print(f"{text[0:100]} \n {i:}{lang} with confidence {prob:.4f}")
                        print(f"Text length: {len(text)}")
                        print("="*80)
                        
                        i += 1
                        if i >= 40:
                            break
                except Exception as e:
                    print("Decode error:", e)
def test_identify_language(warc_path):

    # 读取 WARC 文件，提取文本  
    i = 0 
    texts = []
    with gzip.open(warc_path, 'rb') as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type == 'response':
                payload = record.content_stream().read()
                try:
                    text = run_extract_text_from_html_bytes(payload)
                    if len(text.strip()) > 20:  # 过滤太短的文本
                        texts.append(text)
                        i += 1
                    if i >= 100:
                        break
                except:
                    continue

    # 随机选择 20 条样本
    sample_texts = random.sample(texts, 20)

    # 运行语言识别并人工对比
    num_english = 0
    num_errors = 0

    for text in sample_texts:
        predicted_lang, confidence = run_identify_language(text)
        print("Text snippet:", text[:100].replace("\n", " "))
        print(f"Predicted: {predicted_lang} ({confidence:.2f})")
        
        # 在这里人工标注实际语言（示例用 en/zh）
        true_lang = input("Enter true language (en/zh/other): ").strip()
        
        if true_lang == 'en':
            num_english += 1
        if predicted_lang != true_lang:
            num_errors += 1
            print(f"Classifier error! Predicted {predicted_lang}, true {true_lang}")

    # 统计结果
    print(f"English fraction: {num_english / 20:.2f}")
    print(f"Classifier errors: {num_errors}/20")    

def test_masking_functions(warc_path):
    i = 0
    replaced_samples = []
    with gzip.open(warc_path, 'rb') as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type == 'response':
                payload = record.content_stream().read()
                try:
                    text = run_extract_text_from_html_bytes(payload)  # 你之前实现的文本提取函数
                    email_text, email_count = run_mask_emails(text)
                    phone_text, phone_count = run_mask_phone_numbers(email_text)
                    ip_text, ip_count = run_mask_ips(phone_text)
                    i += 1

                    if email_count + phone_count + ip_count > 0:
                        replaced_samples.append(ip_text)
                    if i >= 1000:
                        break
                except Exception as e:
                    continue

    # 随机查看 20 个替换示例
    sample_to_check = random.sample(replaced_samples, min(20, len(replaced_samples)))
    for i, s in enumerate(sample_to_check, 1):
        print(f"Sample {i}:")
        print(s[:500])  # 只显示前 500 字，防止输出太长
        print("-"*80)

def sampele_urls(sample_size=5000):
    input_path = os.path.join(DATA_PATH, "enwiki-20240420-extracted_urls.txt.gz")
    output_path = os.path.join(DATA_PATH, "subsampled_positive_urls.txt")
    sample_size = 5000  # 你想抽取多少条 URL

    # 打开 gzip 文件，读取所有 URL
    with gzip.open(input_path, "rt", encoding="utf-8") as f:
        urls = f.readlines()

    # 随机抽样
    sampled_urls = random.sample(urls, sample_size)

    # 保存到新文件
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(sampled_urls)

    print(f"Saved {len(sampled_urls)} URLs to {output_path}")

def fetch_and_write(url, writer):
    TIMEOUT = 5
    url = url.strip()
    if not url:
        return None
    try:
        r = requests.get(url, timeout=TIMEOUT)
        # WARC record 的 headers
        http_headers = StatusAndHeaders(f"{r.status_code} {r.reason}", [(k, v) for k, v in r.headers.items()], protocol="HTTP/1.0")
        record = writer.create_warc_record(url, 'response', payload=r.content, http_headers=http_headers)
        writer.write_record(record)
        return url
    except Exception as e:
        return None
def urls_to_warc():
    URL_FILE = os.path.join(DATA_PATH, "subsampled_positive_urls.txt")  # 输入 URL 列表
    WARC_FILE = os.path.join(DATA_PATH, "subsampled_positive_urls1.warc.gz")  # 输出 WARC 文件
    NUM_THREADS = 8  # 并行抓取线程数
    # 请求超时
    urls = Path(URL_FILE).read_text().splitlines()
    with open(WARC_FILE, 'wb') as out:
        writer = WARCWriter(out, gzip=True)
        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            futures = [executor.submit(fetch_and_write, url, writer) for url in urls]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    print(f"Saved: {result}")

def run_text_preprocess(text: str) -> str | None:
    """
    1. run_gopher_quality_filter
    2. mask_pii
    """
    if not run_gopher_quality_filter(text):
        return None

    n_replacements = 0
    text = text.replace('\n', ' ')

    masked_cnt_total = 0
    masked = text
    # 依次应用三个mask
    for mask_pii in [run_mask_emails, run_mask_ips, run_mask_phone_numbers]:
        masked, masked_cnt = mask_pii(masked)
        masked_cnt_total += masked_cnt
    
    # 输出仅当有替换发生时
    if masked != text:
        n_replacements += 1

    return masked

def test_form_dataset_quality_classifier():
    """
    处理、保存一体化，防止内存溢出
    """
    positive_wrc_path = os.path.join(DATA_PATH, "subsampled_positive_urls.warc.warc.gz")
    num_examples = 0
    with gzip.open(positive_wrc_path, 'rb') as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type == 'response':  # 只取网页响应
                payload = record.content_stream().read()
                text = run_extract_text_from_html_bytes(payload)
                if text:
                    text = run_text_preprocess(text)
                    if text:
                        with open(os.path.join(DATA_PATH, "train.txt"), 'a', encoding='utf-8') as f:
                            f.write(f"__label__wiki {text}\n")
                    num_examples += 1
    num_bytes_per_example = 100000
    filepath = os.path.join(DATA_PATH, "example.warc.gz")
    with open(filepath, "rb") as f:
        warc_bytes = f.read()
    i = 0
    num_examples_cc = 0
    with tqdm(total=num_examples, desc="extracting examples") as pbar:
        while num_examples_cc < num_examples:
            warc_bytes_example = warc_bytes[i * num_bytes_per_example : (i + 1) * num_bytes_per_example]
            text = run_extract_text_from_html_bytes(warc_bytes_example)
            if text:
                text = run_text_preprocess(text)
                if text:
                    with open(os.path.join(DATA_PATH, "train.txt"), 'a', encoding='utf-8') as f:
                        f.write(f"__label__cc {text}\n")
                    pbar.update(1)
                    num_examples_cc += 1
            i += 1
            
def test_train_fasttest_model():
    import fasttext

    # 训练
    model = fasttext.train_supervised(
        input=os.path.join(DATA_PATH, "train.txt"), 
        lr=0.5, 
        epoch=5, 
        wordNgrams=2, 
        dim=100,
        verbose=2,
    )

    model.save_model(MODEL_PATH / "quality_classifier.ftz")

    print("训练完成, （训练集上）测试结果如下:")
    result = model.test(os.path.join(DATA_PATH, "train.txt"))
    print(f"Precision: {result[1]}")
    print(f"Recall:    {result[2]}")
    print(f"Tested samples: {result[0]}")
if __name__ == "__main__":
    # test_extract_text_from_html_bytes(
    #     "/home/chenkaixu/assignment4-data/data/example.warc.gz"
    #     )
    # generate_wet_from_warc(
    # "/home/chenkaixu/assignment4-data/data/example.warc.gz",
    # "/home/chenkaixu/assignment4-data/data/example.wet1.gz"
    # )
    
    # test identify language
    # identify_language(
    #     "/home/chenkaixu/assignment4-data/data/example.warc.gz"
    # )
    # test_identify_language(
    #     "/home/chenkaixu/assignment4-data/data/example.warc.gz"
    # )
    # test_masking_functions(
    #     "/home/chenkaixu/assignment4-data/data/example.warc.gz"
    # )
    # sampele_urls()
    # urls_to_warc()
    test_form_dataset_quality_classifier()
    test_train_fasttest_model()
    pass