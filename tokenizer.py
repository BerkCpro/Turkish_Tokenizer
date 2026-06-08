import regex as re
from collections import Counter
import json
from tqdm import tqdm

vocab_size = 32000


TURKISH_CODE_PATTERN = r""" ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
compiled_pattern = re.compile(TURKISH_CODE_PATTERN)

class SimpleTokenizer:

    def __init__(self, vocab_size=vocab_size):

        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {}

        for i in range(256):
            self.vocab[i] = bytes([i])

        self.special_tokens = {
            "<|endoftext|>": vocab_size -2,
            "[CODE_START]": vocab_size -1,
        }

        for token,idx in self.special_tokens.items():
            self.vocab[idx] = token.encode("utf-8")

    def get_stats(self,ids_list):

        counts = Counter()
        for chunk in ids_list:
            for i in range(len(chunk) - 1):
                pair = (chunk[i], chunk[i + 1])
                counts[pair] += 1
        return counts

    def merge(self,ids_list,pair,idx):
        new_ids_list = []
        for chunk in ids_list:
            new_chunk = []
            i = 0
            while i <len(chunk):
                if i< len(chunk) - 1 and chunk[i] == pair[0] and chunk [i+1] == pair[1]:
                    new_chunk.append(idx)
                    i += 2
                else:
                    new_chunk.append(chunk[i])
                    i += 1
            new_ids_list.append(new_chunk)
        return new_ids_list

    def train(self, text):
        from collections import defaultdict

        lines = [line.strip() for line in text.split("\n") if line.strip()]

        word_chunks = Counter()
        for line in lines:
            tokens = compiled_pattern.findall(line)
            for chunk in tokens:
                word_chunks[tuple(chunk.encode("utf-8"))] += 1

        stats = Counter()
        for chunk, freq in word_chunks.items():
            for i in range(len(chunk) - 1):
                stats[(chunk[i], chunk[i+1])] += freq

        pair_to_words = defaultdict(list)
        for chunk in word_chunks:
            for i in range(len(chunk) - 1):
                pair_to_words[(chunk[i], chunk[i+1])].append(chunk)

        num_merges = self.vocab_size - 256 - len(self.special_tokens)


        for i in tqdm(range(num_merges)):
            if not stats:
                stats = Counter({k: v for k, v in stats.items() if v > 0})
                if not stats:
                    print("Eğitim gerçekten bitti, başka çift kalmadı.")
                    break

            pair = max(stats, key=stats.get)
            new_id = 256 + i

            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            old_chunks = list(pair_to_words[pair])
            del pair_to_words[pair]

            p0, p1 = pair

            for chunk in old_chunks:
                freq = word_chunks.get(chunk, 0)
                if freq == 0:
                    continue

                new_chunk = []
                j = 0
                while j < len(chunk):
                    if j < len(chunk) - 1 and chunk[j] == p0 and chunk[j+1] == p1:
                        new_chunk.append(new_id)
                        j += 2
                    else:
                        new_chunk.append(chunk[j])
                        j += 1
                new_chunk = tuple(new_chunk)

                del word_chunks[chunk]
                word_chunks[new_chunk] += freq

                for k in range(len(chunk) - 1):
                    stats[(chunk[k], chunk[k+1])] -= freq

                for k in range(len(new_chunk) - 1):
                    stats[(new_chunk[k], new_chunk[k+1])] += freq
                    pair_to_words[(new_chunk[k], new_chunk[k+1])].append(new_chunk)

            if i % 200 == 0:
                stats = Counter({k: v for k, v in stats.items() if v > 0})


    def save(self,model_file_path):

        str_merges = {f"{p[0]},{p[1]}": idx for p,idx in self.merges.items()}

        state = {
            "vocab_size": self.vocab_size,
            "merges": str_merges,
            "special_tokens": self.special_tokens
        }

        with open(model_file_path,"w",encoding = "utf-8") as f:
            json.dump(state,f,ensure_ascii= False, indent = 4)

        print("Tokenizer is succesfully saved ")

    def load(self, model_file_path):

        with open(model_file_path, "r",encoding = "utf-8") as f:
            state = json.load(f)

        self.vocab_size = state["vocab_size"]
        self.special_tokens = state["special_tokens"]

        self.merges = {}
        for k,idx in state["merges"].items():
            p0,p1 = map(int,k.split(","))
            self.merges[(p0,p1)] = idx

        self.vocab = {i: bytes([i]) for i in range(256)}

        sorted_merges = sorted(self.merges.items(), key = lambda item:item[1])
        for (p0,p1), idx in sorted_merges:
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

        for token,idx in self.special_tokens.items():
            self.vocab[idx] = token.encode("utf-8")

        print("Tokenizer is succesfully loaded")


    def decode(self,ids):

        part_bytes = [self.vocab[idx] for idx in ids]

        joined_bytes = b"".join(part_bytes)

        return joined_bytes.decode("utf-8",errors = "replace")


    def encode(self,text):

        special_pattern = re.compile(r"("+"|".join([re.escape(t) for t in self.special_tokens.keys()])+ ")")
        parts = special_pattern.split(text)

        final_ids = []
        for part in parts:
            if not part:
                continue

            if part in self.special_tokens:
                final_ids.append(self.special_tokens[part])

            else:

                tokens = compiled_pattern.findall(part)
                ids_list = [list(chunk.encode("utf-8")) for chunk in tokens]

                for (p0,p1),new_idx in self.merges.items():
                    ids_list = self.merge(ids_list,(p0,p1),new_idx)


                for chunk in ids_list:
                    final_ids.extend(chunk)

        return final_ids

if __name__ == "__main__":
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)

    with open("final_corpus.txt","r",encoding = "utf-8") as f:
        corpus_text = f.read()

    print(f"Total character lenght: {len(corpus_text)}")

    print("Train is started")
    tokenizer.train(corpus_text)
    print("Train is finished")

    model_name = "turkce_bpe.model"
    tokenizer.save(model_name)

    # 5. ENCODE / DECODE TESTİ (Çalışıp çalışmadığını gözümüzle görelim)
    print("\n=== ŞİMDİ TEST ZAMANI ===")
    test_metni = "Fonksiyon yazalım: [CODE_START] def hesapla(x, y):\n    return x + y <|endoftext|>"
    print(f"Orijinal Girdi: {test_metni}")

    # Metni sayılara çeviriyoruz
    token_ids = tokenizer.encode(test_metni)
    print(f"Üretilen Token ID'leri: {token_ids}")

    # Sayıları tekrar metne çeviriyoruz
    cozulen_metin = tokenizer.decode(token_ids)
    print(f"Decode Edilen Sonuç: {cozulen_metin}")


