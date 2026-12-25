"""
Build the IDF table of `extract_keywords` from Vietnamese Wikipedia.

    pip install pyarrow
    huggingface-cli download undertheseanlp/UVW-2026 train.parquet --repo-type dataset --local-dir data
    python build_idf.py data/train.parquet idf.txt

Each line of the output is a lowercase word, a tab and its IDF:
log(number of documents / number of documents with the word).
"""
import argparse
import random
from collections import Counter
from math import log
from multiprocessing import Pool

import pyarrow.parquet as pq

from underthesea import sent_tokenize, word_tokenize

MAX_CHARS = 3000
MIN_QUALITY = 6
# Bot-generated articles about species are half of the corpus
EXCLUDED_CATEGORY = "đơn vị phân loại"


def document_words(text):
    return {
        word.lower()
        for sentence in sent_tokenize(text[:MAX_CHARS])
        for word in word_tokenize(sentence)
        if any(c.isalpha() for c in word)
    }


def load_documents(path, num_docs, seed):
    columns = ["content", "quality_score", "main_category"]
    documents = []
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        documents.extend(
            row["content"] for row in batch.to_pylist()
            if row["quality_score"] >= MIN_QUALITY and row["main_category"] != EXCLUDED_CATEGORY
        )
    random.Random(seed).shuffle(documents)
    return documents[:num_docs]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus")
    parser.add_argument("output")
    parser.add_argument("--num-docs", type=int, default=60000)
    parser.add_argument("--min-df", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    documents = load_documents(args.corpus, args.num_docs, args.seed)
    df = Counter()
    with Pool() as pool:
        for words in pool.imap_unordered(document_words, documents, chunksize=50):
            df.update(words)

    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        for word, count in sorted(df.items()):
            if count >= args.min_df:
                f.write(f"{word}\t{log(len(documents) / count):.2f}\n")
    print(f"{len(documents)} documents, {sum(c >= args.min_df for c in df.values())} words")


if __name__ == "__main__":
    main()
