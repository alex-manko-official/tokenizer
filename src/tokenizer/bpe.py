import copy
from wonderwords import RandomSentence

s = RandomSentence()

text = [s.simple_sentence() for _ in range(1000)]

class BPE:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.merges = []

    def train(self, text):
        text_copy = copy.deepcopy(text)
        tokens = [e for line in text_copy for e in line]
        uniq_tokens = dict.fromkeys(tokens)
        self.vocab = {k: v for k, v in zip(uniq_tokens, [i for i in range(len(uniq_tokens))])}
        while len(self.vocab) < self.vocab_size:
            freqs = {}
            for i in range(len(text_copy)):
                for j in range(len(text_copy[i]) - 1):
                    token_pair = (text_copy[i][j], text_copy[i][j + 1])
                    if freqs.get(token_pair, 0) == 0:
                        freqs[token_pair] = 1
                    else:
                        freqs[token_pair] += 1
            if len(freqs) == 0:
                return
            most_frequent_token_pair = max(freqs.items(), key=lambda x: x[1])[0]
            most_frequent_token = most_frequent_token_pair[0] + most_frequent_token_pair[1]
            for i in range(len(text_copy)):
                j = 0
                line = []
                while j < len(text_copy[i]):
                    if (
                        j + 1 < len(text_copy[i])
                        and (text_copy[i][j], text_copy[i][j + 1]) == most_frequent_token_pair
                    ):
                        line.append(most_frequent_token)
                        j += 2
                    else:
                        line.append(text_copy[i][j])
                        j += 1
                text_copy[i] = line
            self.merges.append(most_frequent_token_pair)
            if most_frequent_token not in self.vocab:
                self.vocab[most_frequent_token] = len(self.vocab)
             
    def encode(self, text):
        text_copy = copy.deepcopy(text)
        for merge in self.merges:
            for i in range(len(text_copy)):
                j = 0
                line = []
                while j < len(text_copy[i]):
                    if (
                        j + 1 < len(text_copy[i])
                        and (text_copy[i][j], text_copy[i][j + 1]) == merge
                    ):
                        line.append(merge[0]+merge[1])
                        j += 2
                    else:
                        line.append(text_copy[i][j])
                        j += 1
                text_copy[i] = line
        tokens = []
        for i in range(len(text_copy)):
            line = []
            for j in range(len(text_copy[i])):
                line.append(self.vocab.get(text_copy[i][j], -1))
            tokens.append(line)
        return tokens

    def decode(self, tokens):
        text = []
        invert_vocab = {k: v for k, v in zip(list(self.vocab.values()), list(self.vocab.keys()))}
        for i in range(len(tokens)):
            line = []
            for j in range(len(tokens[i])):
                line.append(invert_vocab.get(tokens[i][j], "<unk>"))
            text.append("".join(line))
        return text

tokenizer = BPE(1000)
tokenizer.train(text)
text_tokens = tokenizer.encode(text)
decoded_text = tokenizer.decode(text_tokens)

print(text == decoded_text)

print(text_tokens)