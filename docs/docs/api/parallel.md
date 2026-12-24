# Parallel processing

Underthesea functions can be called from several threads and from several processes.

## Processing a large corpus

Use processes to go faster, and process the corpus in blocks of lines, so the
memory usage does not depend on the size of the corpus:

```python
from itertools import islice
from multiprocessing import Pool

from underthesea import word_tokenize


def tokenize(line):
    return word_tokenize(line.strip(), format="text")


if __name__ == "__main__":
    with open("corpus.txt", encoding="utf-8") as fin, \
            open("corpus.tok.txt", "w", encoding="utf-8") as fout, \
            Pool(4) as pool:
        while block := list(islice(fin, 20_000)):
            for result in pool.map(tokenize, block, chunksize=500):
                fout.write(result + "\n")
```

- Don't pass the whole corpus to `Pool.map`: it keeps all the inputs and all the
  results in memory. `Pool.imap` also reads its whole input ahead of the workers.
- Each process loads its own copy of the models, so choose the number of processes
  according to the available memory as well as the number of cores.

## Threads

```python
from concurrent.futures import ThreadPoolExecutor

from underthesea import word_tokenize

with ThreadPoolExecutor(4) as executor:
    results = list(executor.map(word_tokenize, ["Chàng trai 9X Quảng Trị", "Xin chào Việt Nam"]))
```

Threads share one copy of each model, loaded once. They are convenient in a
multithreaded program such as a web server, but they do **not** make tokenizing or
tagging faster, because of the Python global interpreter lock (GIL).
